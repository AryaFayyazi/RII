"""Reading with inhibition against writing a clean state first (PREREGISTRATIONS MC and RW in docs/rii.md).

tasks   chat  MemConflict chats (scripts/memconflict_build.py): questions on the user's current state and on preferences that stay valid
        fc    FC-Fresh (split test3), prompts of scripts/fcfresh_run.py
arms    fbase  the model reads the context                          (base: the same through the reference attention code)
        fg:GATE:BETA:src:q  RII                                     (g:...: reference code; for models outside the fast path)
        rw     state rewriting: the same model first rewrites the context, keeping only the latest version of everything, and then
               answers from its own rewrite alone. Costs one long generation per context.
Greedy decoding. ok = normalised gold value is a substring of the answer (as in every experiment of the paper); old = an earlier value is.
Rows are written after every context; seconds are measured per context (prefix) and per question."""
import argparse, ast, json, os, re, string, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--task", choices=["chat", "fc"], required=True); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--data", required=True); ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--split", default="test3"); ap.add_argument("--ctx", type=int, nargs="*"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=1024)
ap.add_argument("--max-new", type=int, default=0, help="0: 16 (fc, as in the paper), 24 (chat)"); ap.add_argument("--rw-max", type=int, default=0, help="0: 10000 (fc), 1500 (chat)"); ap.add_argument("--device", default="cuda")
a = ap.parse_args(); MAXN = a.max_new or (16 if a.task == "fc" else 24); RWM = a.rw_max or (10000 if a.task == "fc" else 1500)
_t = ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fcfresh_run.py")).read()); FC = dict(re=re, string=string)
for n in _t.body:      # the FC prompts and the answer normalisation, taken from the runner of the main results
    if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("SYSTEM", "MEMO", "QUERY", "TS")) or (isinstance(n, ast.FunctionDef) and n.name == "norm"):
        exec(compile(ast.Module([n], []), "fcfresh_run.py", "exec"), FC)
norm = FC["norm"]
CHAT = "I will give you several chats between you and a user, in the order in which they took place. Please answer the question based on the chats.\n\n\nChats:\n\n{}"
CHAT_RW = "Below is a profile of a user, written from earlier chats between you and the user. Please answer the question based on the profile.\n\n\nProfile:\n\n{}"
CHAT_Q = "\n\nThe chats end here. Question: {} Answer with the value only, in a few words.\nAnswer:"
RW = dict(fc=("Below is a knowledge pool. Each fact has a serial number, and a newer fact has a larger serial number. Some facts are changed later by a newer fact. "
              "Rewrite the pool so that it states only what is true at the end: when several facts give different values for the same thing, keep only the newest one. "
              "Keep every other fact. Keep the serial numbers and the wording. Output only the facts, one per line.\n\n{}\n\nThe pool ends here. Write the rewritten pool."),
          chat=("Below are chats between you and a user, in the order in which they took place.\n\n{}\n\nThe chats end here. Write a profile of the user as things stand after "
                "the last chat: where the user lives, the work (company, job title, industry), the relationship (status, partner), and every preference together with "
                "the situation it belongs to. When something changed, state only the latest value. Output only the profile, one fact per line."))
tok = AutoTokenizer.from_pretrained(a.model); arms = a.arms.split(",")
fast = any(x.startswith(("fbase", "fg")) for x in arms); BASE = "fbase" if fast else "base"; attn = "rif_fast" if fast else "rif"
if fast: from std import rif_fast as RF
m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=attn, device_map="auto") if os.environ.get("RIF_DEVMAP")
     else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=attn).to(a.device)).eval()
nH = m.config.get_text_config().num_attention_heads; SRC = {}; STOP = stop_ids(tok); KW = VAR.tmpl_kwargs(tok, 0)
for i in torch.load(a.heads).flatten().argsort(descending=True)[:a.k]: SRC.setdefault(int(i) // nH, []).append(int(i) % nH)
enc = lambda t: tok(t, add_special_tokens=False, return_tensors="pt").input_ids.to(a.device)
templ = lambda msgs: tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **KW)
sync = lambda: torch.cuda.synchronize() if torch.cuda.is_available() else None


def reader(arm, ids):
    R.REG["chunk"] = a.chunk; p = arm.split(":")
    if p[0] == "fbase": return RF.FastRII(m, ids, None)
    if p[0] == "base": return R.Prefix(m, ids, {})
    assert p[0] in ("g", "fg") and p[3:] == ["src", "q"], arm
    cfg = dict(src=SRC, dst=SRC, beta=float(p[2]), gate=p[1], nin=ids.shape[1])
    return RF.FastRII(m, ids, cfg) if p[0] == "fg" else R.GPrefix(m, ids, cfg)


def fc_memory(lines):
    chunks, cur, n = [], [], 0
    for l in lines:
        k = len(tok.encode(l, add_special_tokens=False))
        if n + k > 4096 and cur: chunks.append(" ".join(cur)); cur, n = [], 0
        cur.append(l); n += k
    if cur: chunks.append(" ".join(cur))
    return "\n".join(FC["MEMO"].format(time_stamp=FC["TS"], context=x) for x in chunks).strip()


def prompt(c, rewrite=None):
    """-> (text before the question, function question -> full prompt)."""
    if a.task == "fc":
        mem = fc_memory([f"{n + 1}. {f}" for n, f in enumerate(c["facts"])] if rewrite is None else [l for l in rewrite.splitlines() if l.strip()])
        full = lambda q: templ([{"role": "system", "content": FC["SYSTEM"]}, {"role": "user", "content": mem + "\n" + FC["QUERY"].format(question=q)}])
        mark = "Pretend you are a knowledge management system"
    else:
        body = CHAT.format(chats(c)) if rewrite is None else CHAT_RW.format(rewrite)
        q_ = CHAT_Q if rewrite is None else CHAT_Q.replace("The chats end here.", "The profile ends here.")
        full = lambda q: templ([{"role": "user", "content": body + q_.format(q)}]); mark = q_.split(" Question")[0]
    x = full("X"); return x[:x.rindex(mark)], full


def chats(c):
    return "\n\n".join(f"### Chat {i + 1} ({s['date']})\n" + "\n".join(f"{r}: {t}" for r, t in s["turns"]) for i, s in enumerate(c["sessions"]))


ctxs = [c for c in json.load(open(a.data))["contexts"] if (a.task == "chat" or c["split"] == a.split) and (not a.ctx or c["id"] in a.ctx)]
res = dict(args=vars(a), src={str(k): v for k, v in SRC.items()}, rows=[], ctx=[])
if os.path.exists(a.out): res = json.load(open(a.out))
done = {(r["ctx"], r["arm"]) for r in res["ctx"]}; os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
for c in ctxs:
    for arm in arms:
        if (c["id"], arm) in done: continue
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        info = dict(ctx=c["id"], arm=arm); rw = None
        if arm == "rw":
            src = "\n".join(f"{n + 1}. {f}" for n, f in enumerate(c["facts"])) if a.task == "fc" else chats(c)
            ids = enc(templ([{"role": "user", "content": RW[a.task].format(src)}])); sync(); t0 = time.time()
            P = reader(BASE, ids[:, :-1]); g = P.answer(ids[:, -1:], RWM, STOP); del P; sync()
            rw = tok.decode(g, skip_special_tokens=True); info |= dict(rewrite=rw, rw_tokens=len(g), rw_cut=len(g) >= RWM, rw_sec=time.time() - t0)
        pre, full = prompt(c, rw); ids = enc(pre); sync(); t0 = time.time()
        P = reader(BASE if arm == "rw" else arm, ids); sync(); info |= dict(T=int(ids.shape[1]), prefix_sec=time.time() - t0); t0 = time.time(); rows = []
        for i, x in enumerate(c["qs"][:a.limit] if a.limit else c["qs"]):
            f = full(x["q"]); assert f.startswith(pre)
            pred = tok.decode(P.answer(enc(f[len(pre):]), MAXN, STOP), skip_special_tokens=True); kind = x.get("kind") or ("changed" if x["conflict"] else "stable")
            rows.append(dict(ctx=c["id"], user=c.get("user", c["id"]), part=c.get("part"), i=i, arm=arm, kind=kind, attr=x.get("attr"), gold=x["gold"], pred=pred,
                             ok=norm(x["gold"]) in norm(pred), old=any(norm(o) in norm(pred) for o in x["olds"])))
        sync(); info |= dict(answer_sec=time.time() - t0, nq=len(rows), peak_gib=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None)
        del P; torch.cuda.empty_cache(); res["rows"] += rows; res["ctx"].append(info); json.dump(res, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
        print(f"ctx={c['id']} {arm} T={info['T']} questions={len(rows)} read={info['prefix_sec']:.0f}s answer={info['answer_sec']:.0f}s rewrite={info.get('rw_tokens', 0)} tokens", flush=True)   # no scores in the log
print("done")

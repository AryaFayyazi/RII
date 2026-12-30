"""How much could a more selective trace gain? (PREREGISTRATION SEL in docs/rii.md; small models, CPU.) FC-Mix contexts and prompts of the paper.
Arms      base, rii (method of record), and four arms that inhibit only while the question is answered (the context is read without inhibition):
  ans     the full trace
  super   trace on superseded facts only (oracle: needs to know which facts are outdated)
  rel     trace on facts that state the asked relation only (depends on the question: relevance by attribute)
  ent     only retrievals made while reading facts about the asked person (depends on the question: relevance by entity)
The first four positions (sink rule) keep their trace in super and rel. Greedy, 16 tokens, substring score as in scripts/fcfresh_run.py.
Usage: select_probe.py --model M --out F [--heads H] --ctx ..."""
import argparse, ast, json, os, re, string, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True, help="computed and saved if missing"); ap.add_argument("--out", required=True)
ap.add_argument("--data", default="/path/to/data/upd/fcmix/fcmix_v1.json"); ap.add_argument("--ctx", type=int, nargs="+", required=True); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--arms", default="base,rii,ans,super,rel,ent"); ap.add_argument("--dtype", default="float32"); a = ap.parse_args()
FC = dict(re=re, string=string)
for n in ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fcfresh_run.py")).read()).body:
    if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("SYSTEM", "MEMO", "QUERY", "TS")) or (isinstance(n, ast.FunctionDef) and n.name == "norm"): exec(compile(ast.Module([n], []), "fcfresh_run.py", "exec"), FC)
norm = FC["norm"]; REL = dict(city=" lives in the city of ", employer=" works for the company ", language=" speaks the language "); GATE = "ci30d4+frz+csk4"; BETA = 80.0
tok = AutoTokenizer.from_pretrained(a.model); m = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), attn_implementation="rif").eval(); tc = m.config.get_text_config(); nH = tc.num_attention_heads
if not os.path.exists(a.heads): torch.save(R.induction_scores(m, tc.num_hidden_layers, device="cpu"), a.heads)
SRC = {}; STOP = stop_ids(tok); R.REG["chunk"] = 1024
for i in torch.load(a.heads).flatten().argsort(descending=True)[:16]: SRC.setdefault(int(i) // nH, []).append(int(i) % nH)
enc = lambda t: tok(t, add_special_tokens=False, return_tensors="pt").input_ids


def build(mem, q): return tok.apply_chat_template([{"role": "system", "content": FC["SYSTEM"]}, {"role": "user", "content": mem + "\n" + FC["QUERY"].format(question=q)}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))


@torch.no_grad()
def forward(x, cache, v, n):
    """x after n cached tokens; every row of x is inhibited by the fixed trace v (the question and the answer add none, as in the method of record). -> logits of the last row"""
    R.reset(mode="apply", beta=BETA, dst=SRC, I=v[None, None], Ioff=n, Ifin=v[None]) if v is not None else R.reset()
    o = m(input_ids=x, attention_mask=torch.ones(1, n + x.shape[1], dtype=torch.long), past_key_values=cache, use_cache=True, logits_to_keep=1); R.reset(); return R.pick(o.logits[:, -1])


def answers(cache, T, v, sufs):
    """Greedy answers to several questions under one trace; the instruction text that all questions share is read once."""
    k = 0
    while all(k < s.shape[1] - 1 and s[0, k] == sufs[0][0, k] for s in sufs): k += 1
    if k: forward(sufs[0][:, :k], cache, v, T); R.mark(cache)
    out = []
    for s in sufs:
        t = forward(s[:, k:], cache, v, T + k); n = T + s.shape[1]; g = []
        while len(g) < 16 and int(t) not in STOP: g.append(int(t)); t = forward(t if t.dim() == 2 else t[None], cache, v, n) if len(g) < 16 else t; n += 1
        R.crop(cache, T + k); out.append(tok.decode(g, skip_special_tokens=True))
    R.crop(cache, T); return out


res = dict(args=vars(a), src={str(k): v for k, v in SRC.items()}, rows=[]); D = {c["id"]: c for c in json.load(open(a.data))["contexts"]}
if os.path.exists(a.out): res = json.load(open(a.out))
for cid in a.ctx:
    if any(r["ctx"] == cid for r in res["rows"]): continue
    c = D[cid]; t0 = time.time(); lines = [f"{n + 1}. {f}" for n, f in enumerate(c["facts"])]; mem = " ".join(lines); assert len(tok.encode(mem)) < 4096      # one chunk, as in the runner
    mem = FC["MEMO"].format(time_stamp=FC["TS"], context=mem).strip(); full0 = build(mem, "X"); cut = full0.index("Pretend you are a knowledge management system"); pre = full0[:cut]
    E = tok(pre, add_special_tokens=False, return_offsets_mapping=True); ids = torch.tensor([E["input_ids"]]); T = ids.shape[1]; off = E["offset_mapping"]; pos, F = pre.index(lines[0]), []
    for l in lines: p = pre.index(l, pos); pos = p + len(l); F.append([i for i, (b, e) in enumerate(off) if b < pos and e > p and e > b])
    who = [next((x["q"].split(" does ")[1].rsplit(" ", 1)[0] for x in c["qs"] if f.startswith(x["q"].split(" does ")[1].rsplit(" ", 1)[0] + " ")), None) for f in c["facts"]]; assert None not in who
    att = [next((k for k, v in REL.items() if w + v in f), None) for w, f in zip(who, c["facts"])]; last = {(w, k): n for n, (w, k) in enumerate(zip(who, att)) if k}
    old = [k is not None and last[w, k] != n for n, (w, k) in enumerate(zip(who, att))]; assert sum(old) == sum(len(x["olds"]) for x in c["qs"])
    def mask(sel):
        v = torch.zeros(T); v[:4] = 1
        for n, s in enumerate(sel):
            if s: v[F[n]] = 1
        return v
    I, Ifin = R.gated_trace(m, ids, SRC, GATE, nin=T); rows = torch.cat([I[0, 1:], Ifin], 0) - I[0]; del I                                                            # rows[s] = trace added by position s
    arms = a.arms.split(","); G = R.GPrefix(m, ids, dict(src=SRC, dst=SRC, beta=BETA, gate=GATE, nin=T)); full = G.Ifin[0].clone(); assert torch.allclose(full, rows[:-1].sum(0), atol=1e-4)
    share = lambda v: float(v[4:].sum() / full[4:].sum()); Q = c["qs"][:a.limit] if a.limit else c["qs"]; name = lambda x: x["q"].split(" does ")[1].rsplit(" ", 1)[0]
    f = [build(mem, x["q"]) for x in Q]; assert all(y.startswith(pre) for y in f); sufs = [enc(y[cut:]) for y in f]
    recs = [dict(ctx=cid, p=c["p"], i=i, cat=x["cat"], attr=x["attr"], gold=x["gold"], olds=x["olds"], pred={}, ok={}, old={}, share={}, on_gold={}) for i, x in enumerate(Q)]
    TR = dict(base=lambda k: None, rii=lambda k: full, ans=lambda k: full, super=lambda k: full * mask(old), rel=lambda k: full * mask([y == k for y in att]), ent=lambda k: rows[sorted({s for n, y in enumerate(who) if y == k for s in F[n]})].sum(0))
    key = dict(rel=lambda x: x["attr"], ent=name)      # what the trace of an arm depends on
    for arm in arms:
        grp = {}; [grp.setdefault(key.get(arm, lambda x: 0)(x), []).append(i) for i, x in enumerate(Q)]
        for k, ix in grp.items():
            v = TR[arm](k)      # rii continues the inhibited reading; all other arms the plain one
            for i, y in zip(ix, answers(G.ca if arm == "rii" else G.cc, T, v, [sufs[i] for i in ix])):
                r, x = recs[i], Q[i]; g = F[last[name(x), x["attr"]]]; r["pred"][arm] = y; r["ok"][arm] = norm(x["gold"]) in norm(y); r["old"][arm] = any(norm(o) in norm(y) for o in x["olds"])
                r["share"][arm] = 0. if v is None else share(v); r["on_gold"][arm] = 0. if v is None else float(v[g].sum()) * BETA
    res["rows"] += recs
    del G; json.dump(res, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out); import resource; print(f"ctx {cid} T={T} questions {len(c['qs'])} {time.time() - t0:.0f}s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB", flush=True)
print("done")

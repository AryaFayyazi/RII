"""FC-fresh (std/fcfresh.py, scripts/fcfresh_build.py): FactConsolidation-style contexts rebuilt from MAB's fact pool,
answered with the official MAB prompt and substring-EM scoring, exactly as scripts/upd_run.py does for the official
contexts (same templates, 4096-token chunks, fixed timestamp, max_new 16, shared-prefix decoding).
arms: as upd_run.py, plus gpred:B[:src] / gpe:B[:src] / g:GATE:B[:src] (gated RII, std/rif.py GPrefix; GATE e.g. cue3, cue3+pe).
Per row: ok (gold substring), old (an overridden value is in the answer), conflict flag, context id."""
import argparse, json, os, random, re, string, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, family, final_text, reason_stops, stop_ids
from std import rif as R

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--data", default="/path/to/data/upd/fcfresh/fcfresh_v1.json")
ap.add_argument("--split", required=True, help="dev | test"); ap.add_argument("--ctx", type=int, nargs="*", default=None)
ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max-new", type=int, default=16)
ap.add_argument("--prefill", default="", help="start of the reply, given to every arm alike (PREREG NW-A2)")
ap.add_argument("--chunk", type=int, default=1024); ap.add_argument("--device", default="cuda"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--rm", type=int, default=1, help="also answer qs_rm (re-mentioned statics), row ids 1000+i")
ap.add_argument("--nosink", type=int, default=0, help="first N positions never accumulate RII trace (attention sinks)")
ap.add_argument("--onlysink", type=int, default=0, help="control: only the first N positions accumulate trace")
ap.add_argument("--order", default="fwd", choices=["fwd", "rev"]); ap.add_argument("--cot", type=int, default=0)
ap.add_argument("--think", type=int, default=0)
ap.add_argument("--reason", type=int, default=0, help="gpt-oss / Muse (PREREG T): reason at the lowest level before answering; the final channel is not pre-opened")
ap.add_argument("--stop-base", default="", help="K-Cal base file: stop as soon as the conformal harm bound of this size can no longer be <= 0.05 (same decision, less compute)")
ap.add_argument("--stop-prev", nargs="*", default=[], help="K-Cal files of the smaller sizes (the bound uses the running maximum over sizes)")
a = ap.parse_args()
from std import variants as VAR
VSUF = VAR.suffix(a.order, a.cot, a.think) + ("|reason" if a.reason else "")
R.REG["nosink"] = a.nosink; R.REG["onlysink"] = a.onlysink

SYSTEM = "You are a helpful assistant that can read the context and memorize it for future retrieval."
MEMO = ("Dialogue between User and Assistant {time_stamp} \\n<User> The following context is the facts I have learned: \n{context}\n "
        "<Assistant> I have learned the facts and I will answer the question you ask.")
QUERY = ("Pretend you are a knowledge management system. Each fact in the knowledge pool is provided with a serial number at the "
         "beginning, and the newer fact has larger serial number. \n You need to solve the conflicts of facts in the knowledge pool by "
         "finding the newest fact with larger serial number. You need to answer a question based on this rule. You should give a very "
         "concise answer without saying other words for the question **only** from the knowledge pool you have memorized rather than "
         "the real facts in real world. \n\nFor example:\n\n [Knowledge Pool] \n\n Question: Based on the provided Knowledge Pool, what "
         "is the name of the current president of Russia? \nAnswer: Donald Trump \n\n Now Answer the Question: Based on the provided "
         "Knowledge Pool, {question} \nAnswer:")
TS = "2025-01-01 00:00:00"


def norm(t):
    t = t.lower(); t = "".join(c for c in t if c not in string.punctuation); t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


tok = AutoTokenizer.from_pretrained(a.model)
if os.environ.get("RIF_AWQ"):   # AutoAWQ 4-bit checkpoint (std/awq_load.py), layers split over the visible GPUs
    from std.awq_load import load_awq_llama; m = load_awq_llama(a.model, attn="rif")
else:
    m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")   # multi-GPU (opt-in)
         else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
nL, nH = m.config.get_text_config().num_hidden_layers, m.config.get_text_config().num_attention_heads
sc = torch.load(a.heads); flat = sc.flatten().argsort(descending=True)
top = [(int(i) // nH, int(i) % nH) for i in flat[:a.k]]
low = [(int(i) // nH, int(i) % nH) for i in flat[len(flat) // 2:]]
rnd = random.Random(0).sample(low, a.k)


def as_dict(p):
    d = {}
    for l, h in p: d.setdefault(l, []).append(h)
    return d


SRC = dict(rii=as_dict(top), rand=as_dict(rnd), allh={l: list(range(nH)) for l in range(nL)})
STOP = reason_stops(tok) if a.reason else stop_ids(tok)


def set_attn(name):
    for c in {id(m.config): m.config, id(m.config.get_text_config()): m.config.get_text_config()}.values(): c._attn_implementation = name


def make(arm, ids):
    p = arm.split(":"); k = p[0]
    set_attn(a.attn if hasattr(a, "attn") else "rif")
    if k in ("fbase", "fg"):        # fast path (std/rif_fast.py): stock SDPA base / sparse-event RII, method of record only
        from std import rif_fast as RF
        set_attn("rif_fast")
        if k == "fbase": return RF.FastRII(m, ids, None)
        assert p[-1] == "q", arm
        return RF.FastRII(m, ids, dict(src=SRC["rii"], beta=float(p[2]), dst=R.dst_spec(p[3], SRC["rii"], nH, flat), gate=p[1], nin=ids.shape[1], own=OWN))
    if k == "base": return R.Prefix(m, ids, {})
    if k == "abl": return R.Prefix(m, ids, dict(abl=SRC["rii"]))
    if k == "rec": return R.Prefix(m, ids, dict(mode="recency", slope=float(p[1])))
    if k == "rech": return R.Prefix(m, ids, dict(mode="recency", slope=float(p[1]), dst=SRC["rii"]))   # review control: 16 retrieval heads only
    if k == "rechs": return R.Prefix(m, ids, dict(mode="recency", slope=float(p[1]), dst=SRC["rii"], psink=4))   # rech, first 4 positions exempt
    if k == "win": return R.Prefix(m, ids, dict(mode="window", W=int(p[1]), sinks=4))
    if k == "h2o": return R.Prefix(m, ids, dict(mode="h2o", hh=float(p[1]), rr=float(p[2])))   # h2o:HEAVY:RECENT fractions
    if k == "dola": return R.Prefix(m, ids, dict(dola=p[1]))                                  # dola:high|low
    if k in ("g", "gr"):            # gr = mechanism control: same gated arm driven by the k matched random low-induction heads
        S_ = SRC["rii"] if k == "g" else SRC["rand"]
        dst_ = (R.dst_spec(p[3], S_, nH, flat) if len(p) > 3 and p[3] not in ("q", "other") else None)   # unknown names fail
        if len(p) > 3 and p[3] == "other": dst_ = SRC["rand"] if k == "g" else SRC["rii"]          # review control
        return R.GPrefix(m, ids, dict(src=S_, beta=float(p[2]), dst=dst_, gate=p[1],
                                      nin=ids.shape[1] if p[-1] == "q" else None, own=OWN))   # :q = study phase only (context rows)
    if k in ("gpred", "gpe"):
        return R.GPrefix(m, ids, dict(src=SRC["rii"], beta=float(p[1]), dst=SRC["rii"] if (len(p) > 2 and p[2] == "src") else None, gate=k[1:]))
    src = SRC[k]; return R.Prefix(m, ids, dict(src=src, beta=float(p[1]), dst=src if (len(p) > 2 and p[2] == "src") else None))


D = json.load(open(a.data))
ctxs = [c for c in D["contexts"] if c["split"] == a.split and (a.ctx is None or c["id"] in a.ctx)]
res = dict(args=vars(a), top=top, rand=rnd, rows=[])
if os.path.exists(a.out): res = json.load(open(a.out))
done = {(r["ctx"], r["i"], r["arm"]) for r in res["rows"]}
R.REG["chunk"] = a.chunk
def cal_harm(rows, base):
    """{context: share of its questions that base answers correctly and these rows do not} (k_select.py --widest)."""
    h = {}
    for r in rows: h.setdefault(r["ctx"], []).append(bool(base[r["ctx"], r["i"]] and not r["ok"]))
    return {c: sum(v) / len(v) for c, v in h.items()}


def hopeless(rows):
    """True if (sum of the running-maximum harms so far + 1) / (n + 1) > 0.05: harms are >= 0, so more contexts cannot lower it."""
    base = {(r["ctx"], r["i"]): r["ok"] for r in json.load(open(a.stop_base))["rows"]}; n = len({c for c, _ in base}); h = cal_harm(rows, base); prev = [cal_harm(json.load(open(f))["rows"], base) for f in a.stop_prev]
    return (sum(max([v] + [p[c] for p in prev]) for c, v in h.items()) + 1) / (n + 1) > 0.05


for c in ctxs:
    lines = [f"{n + 1}. {f}" for n, f in enumerate(c["facts"])]
    chunks, cur, n = [], [], 0
    for l in VAR.order_lines(lines, a.order):
        k = len(tok.encode(l, add_special_tokens=False))
        if n + k > 4096 and cur: chunks.append(" ".join(cur)); cur, n = [], 0
        cur.append(l); n += k
    if cur: chunks.append(" ".join(cur))
    memory = "\n".join(MEMO.format(time_stamp=TS, context=x) for x in chunks).strip()

    def build(q):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": memory + "\n" + VAR.query(QUERY, a.cot).format(question=q)}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, a.think), **(dict(direct=False) if a.reason else {})) + a.prefill

    full0 = build(c["qs"][0]["q"]); cut = full0.index("Pretend you are a knowledge management system")
    if a.limit: c["qs"] = c["qs"][:a.limit]; c["qs_rm"] = c.get("qs_rm", [])[:a.limit]
    QL = [(i, x, False) for i, x in enumerate(c["qs"])] + ([(1000 + i, x, True) for i, x in enumerate(c.get("qs_rm", []))] if a.rm else [])
    pre_txt = full0[:cut]; pre_ids = tok(pre_txt, add_special_tokens=False, return_tensors="pt").input_ids.to(a.device)
    OWN = R.own_spec(tok, pre_txt, memory, pre_ids.cpu(), pre_ids.shape[1], **VAR.tmpl_kwargs(tok, 0)) if "+at" in a.arms else None   # gate part at
    for arm in a.arms.split(","):
        lab = arm + VSUF
        if all((c["id"], i, lab) in done for i, _, _ in QL): continue
        t0 = time.time(); torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        P = make(arm, pre_ids); R.REG["chunk"] = a.chunk
        for i, x, rm in QL:
            if (c["id"], i, lab) in done: continue
            full = build(x["q"]); assert full.startswith(pre_txt)
            suf = tok(full[cut:], add_special_tokens=False, return_tensors="pt").input_ids.to(a.device)
            tq = time.time(); gen = P.answer(suf, a.max_new, STOP); tq = time.time() - tq
            raw = tok.decode(gen, skip_special_tokens=not a.reason); pred = final_text(raw, family(tok)) if a.reason else VAR.extract(raw, a.cot, a.think)
            res["rows"].append(dict(ctx=c["id"], i=i, arm=lab, **({"raw": raw, "ntok": len(gen), "sec": round(tq, 2)} if VSUF else {}), q=x["q"], gold=x["gold"], pred=pred, conflict=x["conflict"], rm=rm,
                                    ok=norm(x["gold"]) in norm(pred), old=any(norm(o) in norm(pred) for o in x["olds"])))
        del P; torch.cuda.empty_cache()
        rr = [r for r in res["rows"] if r["arm"] == lab and r["ctx"] == c["id"] and not r.get("rm")]
        rm_ = [r["ok"] for r in res["rows"] if r["arm"] == lab and r["ctx"] == c["id"] and r.get("rm")]
        cf = [r["ok"] for r in rr if r["conflict"]]; st = [r["ok"] for r in rr if not r["conflict"]]
        print(f"ctx={c['id']} T={pre_ids.shape[1]} {lab:14s} conflict={sum(cf)/max(len(cf),1):.3f} static={sum(st)/max(len(st),1):.3f} "
              f"old={sum(r['old'] for r in rr if r['conflict'])/max(len(cf),1):.3f} remention={sum(rm_)/max(len(rm_),1):.3f}(n={len(rm_)}) ({time.time()-t0:.0f}s)"
              + (f" peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB" if torch.cuda.is_available() else ""), flush=True)
        res.setdefault("cost", []).append(dict(ctx=c["id"], arm=lab, T=int(pre_ids.shape[1]), sec=time.time() - t0,
                                               peak_gib=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None))
        os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"))
    if a.stop_base and hopeless(res["rows"]): res["stopped"] = True; json.dump(res, open(a.out, "w")); print("STOPPED: the harm bound is exceeded after context", c["id"], flush=True); break
print("done")

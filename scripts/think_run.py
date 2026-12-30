"""RII and reasoning models (docs/rii.md, PREREG W). FC-Fresh contexts, prompts and scoring as scripts/fcfresh_run.py.
For every question:
  direct   answer without thinking: base, U
  budget B the model thinks (greedy) for at most B tokens, the thinking is closed, the answer follows:
           base: thinking and answer without RII;  late: the same thinking, answer with RII;  all: thinking and answer with RII (--all 1)
           one thinking run per question serves every budget (greedy prefixes), so the budgets are paired
  signals  conflict signals read from the question before any answer: what the retrieval heads of the unmodified model look at, weighted by the RII
           trace (v_max, v_mean, p_max), the number of earlier matches of the question's cue (rep); confidence of the direct base answer
Qwen3: SDPA path (fbase / fg); gpt-oss: reference path with 256-row chunks."""
import argparse, json, os, random, re, string, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, family, stop_ids
from std import rif as R, rif_fast as RF, variants as VAR

ap = argparse.ArgumentParser()
for f in ("--model", "--heads", "--data", "--split", "--out"): ap.add_argument(f, required=True)
ap.add_argument("--gate", default="ci30d4+frz+csk4"); ap.add_argument("--beta", type=float, default=80.0); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--budgets", default="32,64,128,256,512"); ap.add_argument("--max-think", type=int, default=2048); ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--all", type=int, default=0); ap.add_argument("--nctx", type=int, default=0); ap.add_argument("--per", type=int, default=0, help="questions per kind and context (0: all)")
ap.add_argument("--rm", type=int, default=1); ap.add_argument("--chunk", type=int, default=1024); ap.add_argument("--device", default="cuda"); ap.add_argument("--ref", type=int, default=0, help="1: reference path for every model")
ap.add_argument("--effort", default="", help="reasoning_effort of the chat template (Qwen3.8: medium is the level without an extra system instruction)")
a = ap.parse_args()
src_ = open(os.path.join(ROOT, "scripts", "fcfresh_run.py")).read(); ns = {"re": re, "string": string}        # the same prompt and scorer, not a copy
exec(src_[src_.index('SYSTEM = "'):src_.index("tok = AutoTokenizer")], ns); SYSTEM, MEMO, QUERY, TS, norm = (ns[k] for k in ("SYSTEM", "MEMO", "QUERY", "TS", "norm"))

tok = AutoTokenizer.from_pretrained(a.model); fam = family(tok); assert fam in (None, "gpt_oss"), fam
kw_ = dict(dtype=torch.bfloat16, attn_implementation="rif")
m = (AutoModelForCausalLM.from_pretrained(a.model, device_map="auto", **kw_) if os.environ.get("RIF_DEVMAP") else AutoModelForCausalLM.from_pretrained(a.model, **kw_).to(a.device)).eval()
cfg = m.config.get_text_config(); nH = cfg.num_attention_heads; sc = torch.load(a.heads); SRC = {}
for i in sc.flatten().argsort(descending=True)[:a.k]: SRC.setdefault(int(i) // nH, []).append(int(i) % nH)
HYBRID = "linear_attention" in (getattr(cfg, "layer_types", None) or [])
FAST = fam is None and not a.ref and not HYBRID; R.REG["chunk"] = a.chunk; enc = lambda s: tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to(a.device)


def set_attn(name):
    for c in {id(m.config): m.config, id(cfg): cfg}.values(): c._attn_implementation = name


ARM = lambda ids: dict(src=SRC, beta=a.beta, dst=SRC, gate=a.gate, nin=ids.shape[1])
class P_:
    """base or U on one context; sets its attention implementation before every call."""
    def __init__(s, ids, rii):
        s.att = "rif_fast" if FAST else "rif"; set_attn(s.att); R.REG["chunk"] = a.chunk
        s.p = RF.FastRII(m, ids, ARM(ids) if rii else None) if FAST else (R.GPrefix(m, ids, ARM(ids)) if rii else R.Prefix(m, ids, {})); R.REG["chunk"] = a.chunk
    def answer(s, *x, **k): set_attn(s.att); R.REG["chunk"] = a.chunk; return s.p.answer(*x, **k)


STOP = stop_ids(tok)
if fam is None:
    END = tok.convert_tokens_to_ids("</think>"); TSTOP = STOP | {END}; CLOSE = lambda done: enc("</think>\n\n" if done else "\n</think>\n\n")
else:
    END = tok.convert_tokens_to_ids("<|end|>"); TSTOP = STOP; CLOSE = lambda done: enc("<|end|><|start|>assistant<|channel|>final<|message|>")
FINAL = None if fam is None else enc("<|channel|>final<|message|>")[0].tolist()


def think(P, suf):
    g = P.answer(suf, a.max_think, TSTOP); done = len(g) < a.max_think
    if FINAL:                                                   # the model may skip its reasoning and open the final channel itself
        for i in range(len(g) - len(FINAL) + 1):
            if g[i:i + len(FINAL)] == FINAL: return g[:i], True
    return g, done


@torch.no_grad()
def signals(G, pre, suf, qspan):
    """v_r = sum_j abar[r, j] I[j], p_r = sum_j abar[r, j] 1[I_j >= .05] over the rows r of the question (sinks j < 4 left out); rep = largest number
    of earlier occurrences, in the context, of a cue (<= 8 tokens, >= 3 nats) that ends in the question."""
    set_attn("rif"); R.REG["chunk"] = a.chunk; T, S = pre.shape[1], suf.shape[1]
    ab, h = G._gcollect(suf, T + S); R.crop(G.cc, T); ab = ab[0, :, 4:T].float(); I = G.Ifin[0, 4:T].float(); q = list(range(*qspan))
    v = (ab * I).sum(-1)[q]; p = (ab * (I >= .05)).sum(-1)[q]
    lp = torch.log_softmax(R._lmh(m)(torch.cat([G.hlast, h[:, :-1]], 1)).float(), -1); s = -torch.gather(lp, 2, suf[:, :, None])[0, :, 0]
    x, y = suf[0], pre[0]; rep = 0
    for r in q:
        al = torch.ones(T, dtype=torch.bool, device=x.device); info = torch.zeros(T, device=x.device); e = torch.arange(T, device=x.device)
        for k in range(min(R.CI_KMAX, r - qspan[0] + 1)): al &= (e - k >= 0) & (y[(e - k).clamp(min=0)] == x[r - k]); info += al * s[r - k]
        rep = max(rep, int((info >= 3.0).sum()))
    return dict(v_max=float(v.max()), v_mean=float(v.mean()), p_max=float(p.max()), rep=rep)


def scored(g, x):
    t = tok.decode(g, skip_special_tokens=True).strip(); return dict(pred=t, ok=norm(x["gold"]) in norm(t), old=any(norm(o) in norm(t) for o in x["olds"]))


D = json.load(open(a.data)); ctxs = [c for c in D["contexts"] if c["split"] == a.split]; ctxs = ctxs[:a.nctx] if a.nctx else ctxs
res = json.load(open(a.out)) if os.path.exists(a.out) else dict(args=vars(a), heads={str(k): v for k, v in SRC.items()}, rows=[])
done = {(r["ctx"], r["i"]) for r in res["rows"]}; BUD = [int(b) for b in a.budgets.split(",")]
for c in ctxs:
    QL = [(i, x, "changed" if x["conflict"] else "unchanged") for i, x in enumerate(c["qs"])] + ([(1000 + i, x, "re-mentioned") for i, x in enumerate(c.get("qs_rm", []))] if a.rm else [])
    if a.per:
        g_ = random.Random(c["id"]); QL = [q for k in ("changed", "unchanged", "re-mentioned") for q in (lambda z: g_.sample(z, min(a.per, len(z))))([q for q in QL if q[2] == k])]
    QL = [q for q in QL if (c["id"], q[0]) not in done]
    if not QL: continue
    chunks, cur, n = [], [], 0                                  # 4096-token chunks, as fcfresh_run.py
    for l in [f"{i + 1}. {f}" for i, f in enumerate(c["facts"])]:
        k = len(tok.encode(l, add_special_tokens=False))
        if n + k > 4096 and cur: chunks.append(" ".join(cur)); cur, n = [], 0
        cur.append(l); n += k
    chunks.append(" ".join(cur)); memory = "\n".join(MEMO.format(time_stamp=TS, context=x) for x in chunks).strip()

    def build(q, th):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": memory + "\n" + QUERY.format(question=q)}]
        kw = dict(direct=not th) if fam else {"enable_thinking": bool(th), **({"reasoning_effort": a.effort} if a.effort else {})}; return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
    full0 = build(c["qs"][0]["q"], 0); cut = full0.index("Pretend you are a knowledge management system"); pre = enc(full0[:cut]); t0 = time.time()
    set_attn("rif"); R.REG["chunk"] = a.chunk; G = R.GPrefix(m, pre, ARM(pre)); sig = {}
    for i, x, _ in QL:
        s = build(x["q"], 0)[cut:]; e = tok(s, add_special_tokens=False, return_offsets_mapping=True); q0 = s.rindex(x["q"]); q1 = q0 + len(x["q"])
        rows = [t for t, (u, w) in enumerate(e["offset_mapping"]) if w > q0 and u < q1]; sig[i] = signals(G, pre, enc(s), (rows[0], rows[-1] + 1))
    del G; torch.cuda.empty_cache(); B, U = P_(pre, False), P_(pre, True); t1 = time.time()
    for i, x, kind in QL:
        r = dict(ctx=c["id"], i=i, kind=kind, q=x["q"], gold=x["gold"], olds=x["olds"], sig=sig[i]); s0, s1 = enc(build(x["q"], 0)[cut:]), build(x["q"], 1); assert s1.startswith(full0[:cut]); s1 = enc(s1[cut:])
        t = time.time(); g = B.answer(s0, a.max_new, STOP); r["sec_direct"] = round(time.time() - t, 3); r["direct"] = {"base": scored(g, x), "U": scored(U.answer(s0, a.max_new, STOP), x)}
        lg = torch.log_softmax(B.answer(torch.cat([s0, torch.tensor([g], dtype=torch.long, device=s0.device)], 1) if g else s0, 0, set(), logits_only=True)[0, s0.shape[1] - 1:].float(), -1)
        top2 = lg[0].topk(2).values.exp(); r["conf"] = dict(p1=float(top2[0]), margin=float(top2[0] - top2[1]), ent=float(-(lg[0].exp() * lg[0]).sum()), ans=float(sum(lg[k, z] for k, z in enumerate(g)) / max(1, len(g))))
        t = time.time(); th, fin = think(B, s1); r["sec_think"] = round(time.time() - t, 3); r.update(think=th, fin=fin, ntok=len(th)); memo = {}
        def at(P, z, f_, b): k = len(z) if b is None else min(b, len(z)); return P.answer(torch.cat([s1, torch.tensor([z[:k]], dtype=torch.long, device=s1.device), CLOSE(f_ and k == len(z))], 1), a.max_new, STOP)
        r["budget"] = {}
        for b in BUD + [None]:
            k = len(th) if b is None else min(b, len(th))
            if k not in memo: memo[k] = dict(base=scored(at(B, th, fin, b), x), late=scored(at(U, th, fin, b), x))
            r["budget"]["full" if b is None else str(b)] = memo[k]
        if a.all:
            t = time.time(); tu, fu = think(U, s1); r.update(think_all=tu, fin_all=fu, ntok_all=len(tu), sec_think_all=round(time.time() - t, 3)); r["all"] = {"full" if b is None else str(b): scored(at(U, tu, fu, b), x) for b in BUD + [None]}
        res["rows"].append(r)
    json.dump(res, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
    Z = [r for r in res["rows"] if r["ctx"] == c["id"]]; f = lambda g: " ".join(f"{k[:3]}={sum(g(r) for r in Z if r['kind'] == k) / max(1, sum(r['kind'] == k for r in Z)):.2f}" for k in ("changed", "unchanged"))
    print(f"ctx {c['id']} T={pre.shape[1]} n={len(QL)} direct base {f(lambda r: r['direct']['base']['ok'])} U {f(lambda r: r['direct']['U']['ok'])} full {f(lambda r: r['budget']['full']['base']['ok'])} "
          f"ntok {sum(r['ntok'] for r in Z) / len(Z):.0f} unfinished {sum(not r['fin'] for r in Z)} signals {t1 - t0:.0f}s total {time.time() - t0:.0f}s" + (f" peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB" if torch.cuda.is_available() else ""), flush=True)
    del B, U; torch.cuda.empty_cache() if torch.cuda.is_available() else None
print("THINK_DONE")

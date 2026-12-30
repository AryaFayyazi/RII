"""Margin experiment (PREREGISTRATION MA in docs/rii.md): does the bound of Proposition 2 predict what inhibition does?

PI-LLM streams (46 keys x 24 updates), one next-token question per key ('The current value of <key> is', as in mech_probe.py). At the
last position we save, for every value token of the asked key and every inhibited head: the attention without inhibition, the trace, and
the attention under inhibition, plus the next-token outcome. Everything is computed on a cached prefix (R.Prefix / R.GPrefix, the
code of the main results). From the UNINHIBITED attention a_h and the trace I we compute the fixed-logit prediction, head by head,
    p_h(j) = a_h(j) exp(-beta I_j) / sum_i a_h(i) exp(-beta I_i),
i.e. what Proposition 2 describes: same logits, trace subtracted. No outcome of the inhibited model enters the prediction.
Arms: K<k>B<beta>, e.g. K16B80. Output: torch file, one record per question."""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, pidata, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--gate", default="ci30d4+frz+csk4"); ap.add_argument("--arms", default="K16B80"); ap.add_argument("--U", type=int, default=24)
ap.add_argument("--seeds", type=int, nargs="+", required=True); ap.add_argument("--nkeys", type=int, default=46)
ap.add_argument("--chunk", type=int, default=1024); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
if os.environ.get("RIF_AWQ"):
    from std.awq_load import load_awq_llama; m = load_awq_llama(a.model, attn="rif")
else:
    m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")
         else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
dev = m.get_input_embeddings().weight.device; nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); R.REG["chunk"] = a.chunk
arms = [(int(x[1:].split("B")[0]), float(x.split("B")[1])) for x in a.arms.split(",")]


def src_of(k):
    d = {}
    for i in flat[:k]: d.setdefault(int(i) // nH, []).append(int(i) % nH)
    return d


CAP = {}; _reset = R.reset


def reset(**kw):      # adds the read-out probe to every apply / plain pass and keeps the trace row of the last query
    if CAP.get("src") and CAP.get("on") == kw.get("mode", "off"):
        CAP["pout"] = {}; kw = dict(kw, probe=CAP["src"], pout=CAP["pout"]); CAP["on"] = False
        if kw.get("mode") == "apply": CAP["I"] = kw["I"][0, -1].float().cpu().clone()
    _reset(**kw)


R.reset = reset
att = lambda: torch.cat([CAP["pout"][l][0] for l in sorted(CAP["src"])], 0)      # [K, L], last query row
first = lambda v: tok(" " + v, add_special_tokens=False)["input_ids"][0]


def spans(t, s, off):
    st = np.array([b for b, e in off]); en = np.array([e for b, e in off]); out = {}
    for k in s["keys"]:
        L, pos = [], 0
        for v in s["hist"][k]:
            pat = f"{k}: {v}; "; c = t.index(pat, pos)
            while t[c - 2:c] not in ("; ", "\n\n"): c = t.index(pat, c + 1)
            c0 = c + len(k) + 2; c1 = c0 + len(v); pos = c1
            L.append(np.nonzero((st < c1) & (en > c0))[0].tolist())
        out[k] = L
    return out


def outcome(lg, lat, stale):
    lp = torch.log_softmax(lg.float(), -1); top = int(lg.argmax())
    return dict(ok=top == lat, stale=top in stale and top != lat, lp_lat=float(lp[lat]), lp_stale=float(max(lp[x] for x in stale)))


recs = []
for seed in a.seeds:
    s = pidata.stream(46, a.U, seed); keys = s["keys"][:a.nkeys]
    base_t = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))
    enc = {k: tok(base_t + f"The current value of {k} is", add_special_tokens=False, return_offsets_mapping=True) for k in keys}
    E = [enc[k]["input_ids"] for k in keys]; n0 = min(map(len, E)) - 1
    while any(e[:n0] != E[0][:n0] for e in E): n0 -= 1
    pre = torch.tensor([E[0][:n0]], device=dev); t0 = base_t + f"The current value of {keys[0]} is"
    nin = R.query_start(tok, t0, "What are the current value of each key (", torch.tensor([E[0]])); assert nin < n0
    SP = spans(t0, s, enc[keys[0]]["offset_mapping"])
    Q = {}
    for k in keys:
        lat = first(s["gold"][k]); st = {first(v) for v in s["hist"][k][:-1]}
        idx = [i for sp in SP[k] for i in sp]; occ = [n for n, sp in enumerate(SP[k]) for _ in sp]
        Q[k] = dict(seed=seed, key=k, ambiguous=lat in st, idx=np.array(idx), occ=np.array(occ), lat=lat, st=st, suf=torch.tensor([enc[k]["input_ids"][n0:]], device=dev))
    Ks = sorted({k for k, _ in arms}); A0 = {}
    t1 = time.time(); CAP.clear(); allsrc = src_of(max(Ks)); CAP["src"] = allsrc
    order = [(l, h) for l in sorted(allsrc) for h in allsrc[l]]
    P = R.Prefix(m, pre, {})
    for k in keys:
        CAP["on"] = "off"; lg = P.answer(Q[k]["suf"], 0, set(), logits_only=True)[0, -1]
        A0[k] = att().double(); Q[k]["base"] = outcome(lg, Q[k]["lat"], Q[k]["st"])
    del P; torch.cuda.empty_cache()
    for K, beta in arms:
        src = src_of(K); CAP["src"] = src; CAP["on"] = False
        sel = [order.index((l, h)) for l in sorted(src) for h in src[l]]
        P = R.GPrefix(m, pre, dict(src=src, beta=beta, dst=src, gate=a.gate, nin=nin))
        for k in keys:
            q = Q[k]; CAP["on"] = "apply"; lg = P.answer(q["suf"], 0, set(), logits_only=True)[0, -1]
            I = CAP["I"].double(); A1 = att().double(); a0 = A0[k][sel]; assert I.shape[0] == a0.shape[1] == A1.shape[1]
            x = torch.log(a0.clamp_min(1e-300)) - beta * I; p = torch.softmax(x, -1); ix = torch.tensor(q["idx"])
            q[f"K{K}B{beta:g}"] = dict(outcome(lg, q["lat"], q["st"]), I=I[ix].float().numpy(), a0=a0[:, ix].float().numpy(),
                                       pred=p[:, ix].float().numpy(), a1=A1[:, ix].float().numpy())
        del P; torch.cuda.empty_cache()
    recs += [{k: v for k, v in q.items() if k not in ("suf", "st", "lat")} for q in Q.values()]
    torch.save(dict(args=vars(a), rows=recs), a.out)
    print(f"seed {seed}: {len(keys)} questions, {len(arms)} arms, T={n0}, {time.time() - t1:.0f}s", flush=True)
print("done", len(recs))

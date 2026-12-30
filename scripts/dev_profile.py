"""Development diagnosis (dev streams only, descriptive): where do the retrieval heads look, and where does the trace lie, per update of a key?
For each probed key the prompt ends with 'The current value of <key> is'. Reported per update index (1 = oldest, U = latest), averaged over keys:
attention of the 16 source heads at the readout without and with RII, the trace on the value tokens, and which update the next token begins.
Arms: base | U:B:DST[:GATE]  trace of the 16 source heads, inhibition of strength B in DST = src (the 16), top64 (the 64 heads of highest retrieval score), all
      UR / US: as U, but only for the rows of the question and answer (UR) or only for the rows of the study phase (US)
      OT:DST  oracle trace: the value tokens of every key's update i are masked from its update i+1 onward, in DST    OA  oracle: stale values of the probed key masked
      in every head from the query on.  Oracles use the true positions and only bound what such an intervention can do.
For the base arm the attention of EVERY head on stale and latest values at the readout is stored (head_stale, head_latest).
Usage: dev_profile.py --model M --heads H --keys 46 --U 24 --seeds 0 1 --nkeys 8 --out F [--arms ...] [--k 16]"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, pidata, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=16); ap.add_argument("--keys", type=int, default=46); ap.add_argument("--U", type=int, default=24); ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--nkeys", type=int, default=8); ap.add_argument("--gate", default="ci30d4+frz+csk4"); ap.add_argument("--arms", default="base,U:80:src,UR:80:src,US:80:src,U:80:top64,U:80:all,U:20:all,OT:src,OT:all,OA"); ap.add_argument("--chunk", type=int, default=256); ap.add_argument("--device", default="cuda")
a = ap.parse_args(); tok = AutoTokenizer.from_pretrained(a.model)
m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")
     else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
dev = m.get_input_embeddings().weight.device; nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); src = {}
def topk(k):
    d = {}
    for i in flat[:k]: d.setdefault(int(i) // nH, []).append(int(i) % nH)
    return d
src = topk(a.k); DST = lambda s: src if s == "src" else None if s == "all" else topk(int(s[3:]))
probe = {l: list(range(nH)) for l in range(m.config.get_text_config().num_hidden_layers)}   # layers without attention never fill pout
ft = lambda v: tok(" " + v, add_special_tokens=False)["input_ids"][0]; rows = []
for seed in a.seeds:
    s = pidata.stream(a.keys, a.U, seed); I = If = None
    for key in s["keys"][:a.nkeys]:
        t = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0)) + f"The current value of {key} is"
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True); ids = torch.tensor([enc["input_ids"]], device=dev); off = enc["offset_mapping"]
        st = np.array([b for b, e in off]); en = np.array([e for b, e in off]); nin = R.query_start(tok, t, "What are the current value of each key (", ids); spans = []; ks = []; pos = 0
        for v in s["hist"][key]:
            pat = f"{key}: {v}; "; c = t.index(pat, pos)
            while t[c - 2:c] not in ("; ", "\n\n"): c = t.index(pat, c + 1)
            c0 = c + len(key) + 2; pos = c0 + len(v); spans.append(np.nonzero((st < pos) & (en > c0))[0].tolist()); ks.append(np.nonzero((st < c + len(key) + 1) & (en > c))[0].tolist())
        fs = [ft(v) for v in s["hist"][key]]; res = dict(seed=seed, key=key, T=len(enc["input_ids"]), ambiguous=fs[-1] in fs[:-1])
        with torch.no_grad(): I, If = R.gated_trace(m, ids, src, a.gate, nin=nin)
        TR = {a.gate: (I, If)}                                                             # traces of this prompt, one per gate
        tr = If[0].float().cpu(); res["trace_val"] = [float(tr[x].sum()) for x in spans]; res["trace_key"] = [float(tr[x].sum()) for x in ks]; res["trace_total"] = float(tr.sum())
        T = ids.shape[1]; OI = None; stale = sorted({x for sp in spans[:-1] for x in sp} - set(spans[-1])); last = spans[-1]
        for arm in a.arms.split(","):
            p = arm.split(":")
            with torch.no_grad():
                if arm == "base": R.reset(probe=probe, pout={}, chunk=a.chunk)
                elif p[0] == "U":                                                     # U:B:DST[:GATE]
                    gt = p[3] if len(p) > 3 else a.gate
                    if gt not in TR: TR[gt] = R.gated_trace(m, ids, src, gt, nin=nin); t2 = TR[gt][1][0].float().cpu(); res["trace_val " + gt] = [float(t2[x].sum()) for x in spans]
                    R.reset(mode="apply", beta=float(p[1]), dst=DST(p[2]), I=TR[gt][0], Ifin=TR[gt][1], probe=probe, pout={}, chunk=a.chunk)
                elif p[0] == "UR":                                                    # U, but only for rows of the question and the answer: the study phase is read as in base
                    R.reset(mode="apply", beta=float(p[1]), dst=DST(p[2]), I=I, Ifin=If, rowlim=(nin, 10**9), probe=probe, pout={}, chunk=a.chunk)
                elif p[0] == "US":                                                    # U, but only for rows of the study phase: the readout is not inhibited
                    R.reset(mode="apply", beta=float(p[1]), dst=DST(p[2]), I=I, Ifin=If, rowlim=(0, nin), probe=probe, pout={}, chunk=a.chunk)
                elif p[0] == "OT":
                    if OI is None:
                        OI = torch.zeros(1, T, T, device=dev)
                        for k2 in s["keys"]:
                            L, pos2 = [], 0
                            for v in s["hist"][k2]:
                                pat = f"{k2}: {v}; "; c = t.index(pat, pos2)
                                while t[c - 2:c] not in ("; ", "\n\n"): c = t.index(pat, c + 1)
                                c0 = c + len(k2) + 2; pos2 = c0 + len(v); L.append((int(np.nonzero(en > c)[0][0]), np.nonzero((st < pos2) & (en > c0))[0].tolist()))
                            for i in range(len(L) - 1): OI[0, L[i + 1][0]:, L[i][1]] = 1.0
                    R.reset(mode="apply", beta=80.0, dst=DST(p[1]), I=OI, Ifin=OI[:, -1].clone(), probe=probe, pout={}, chunk=a.chunk)
                elif arm == "OA":
                    row = torch.zeros(1, T, device=dev); row[0, stale] = 1.0
                    R.reset(mode="apply", beta=80.0, dst=None, I=row[:, None].expand(1, T - nin, T).contiguous(), Ioff=nin, Ifin=row, probe=probe, pout={}, chunk=a.chunk)
                else: raise ValueError(arm)
                lg = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1].float().cpu(); po = {l: R.REG["pout"][l][0] for l in sorted(R.REG["pout"])}; R.reset()
            w = torch.cat([po[l][src[l]] for l in sorted(src)], 0).mean(0)
            if arm == "base": res["head_stale"] = {l: [round(float(x), 4) for x in po[l][:, stale].sum(-1)] for l in po}; res["head_latest"] = {l: [round(float(x), 4) for x in po[l][:, last].sum(-1)] for l in po}
            pk = w.topk(min(12, len(w))).indices.tolist()                              # where the 16 heads look: position, weight, trace, text up to the token
            peaks = [(x, round(float(w[x]), 4), round(float(tr[x]), 3), t[off[max(0, x - 5)][0]:off[x][1]]) for x in pk]
            lp = torch.log_softmax(lg, -1); top = int(lg.argmax())
            res[arm] = dict(att_val=[float(w[x].sum()) for x in spans], att_key=[float(w[x].sum()) for x in ks], att_first4=float(w[:4].sum()), att_query=float(w[nin:].sum()), att_intro=float(w[4:ks[0][0]].sum()) if min(min(k) for k in ks) > 4 else 0.0, peaks=peaks, top=[i + 1 for i, f in enumerate(fs) if f == top],
                            lp=[float(lp[f]) for f in fs])
        rows.append(res); print(seed, key, {x: (res[x]["top"][-2:], round(res[x]["lp"][-1] - max(res[x]["lp"][:-1]), 1), round(sum(res[x]["att_val"][:-1]), 2), round(res[x]["att_val"][-1], 2)) for x in a.arms.split(",")}, flush=True)
        json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"))
na = [r for r in rows if not r["ambiguous"]]
for arm in a.arms.split(","):
    print(arm, f"top1 latest {sum(a.U in r[arm]['top'] for r in na) / len(na):.3f}  latest - best outdated (logp) {np.mean([r[arm]['lp'][-1] - max(r[arm]['lp'][:-1]) for r in na]):+.2f}  heads: outdated {np.mean([sum(r[arm]['att_val'][:-1]) for r in na]):.3f} latest {np.mean([r[arm]['att_val'][-1] for r in na]):.3f}  n {len(na)}")

"""Mechanism probe with oracle arms (for PREREGISTRATION Q). Extends attn_probe.py (dev illustration, unchanged).

For each probed key of a PI stream, the prompt is teacher-forced with 'The current value of <key> is' and, at the last position,
we read (a) the mean attention of the top-k induction ("source") heads on the latest value's tokens and on all stale values'
tokens, and (b) the greedy next token. Arms:
  base  unmodified model
  U     RII (gated trace over the sequence, study phase only, nin = query start; == GPrefix by the tests)
  OH    oracle, source heads: at every query row (query start .. readout), the 16 source heads get -beta on every stale value
        token of the key (the same rows U acts on after the study phase)
  OA    oracle, all heads: the same mask in every head of every layer
  OT    oracle trace, source heads: RII with perfect targeting. In every row of the 16 source heads, each value token of every
        key's update i is masked (-beta) from the first token of that key's update i+1 onward (all keys, study and query rows)
Arm design was revised on DEV data before PREREG Q: on Qwen2.5-1.5B (dev seed 0, 3 keys) masking stale values in the 16 heads at the
readout only, or at all query rows, changed no answer while U did, so the fair ceiling must act during the study phase too (OT).
The oracle arms use the ground-truth positions (not label-free); they bound what an attention intervention at the readout can do.
Next-token scoring: lat = first token of ' <latest>'; stale set = first tokens of ' <v>' for stale v. A key is 'ambiguous' when lat
is in the stale set (excluded from top-1 analyses, by the preregistration)."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R, pidata, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--k", type=int, default=16); ap.add_argument("--U", type=int, default=24); ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--gate", default="ci30d4+frz+csk4"); ap.add_argument("--beta", type=float, default=80.0)
ap.add_argument("--nkeys", type=int, default=16, help="probe the first nkeys keys of each stream (stream key order)")
ap.add_argument("--arms", default="base,U,OT,OH,OA"); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
if os.environ.get("RIF_AWQ"):   # AutoAWQ 4-bit checkpoint (std/awq_load.py), layers split over the visible GPUs
    from std.awq_load import load_awq_llama; m = load_awq_llama(a.model, attn="rif")
else:
    m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")
         else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
dev = m.get_input_embeddings().weight.device
nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
arms = a.arms.split(","); rows = []


def first_tok(v): return tok(" " + v, add_special_tokens=False)["input_ids"][0]


def all_spans(t, s, off):
    """key -> list of (row of the update's first token, value token indices), in stream order; the update must start the
    stream or follow '; ' (so a key that is a suffix of another key cannot match)."""
    st = np.array([b for b, e in off]); en = np.array([e for b, e in off]); out = {}
    for k in s["keys"]:
        L, pos = [], 0
        for v in s["hist"][k]:
            pat = f"{k}: {v}; "; c = t.index(pat, pos)
            while t[c - 2:c] not in ("; ", "\n\n"): c = t.index(pat, c + 1)
            c0 = c + len(k) + 2; c1 = c0 + len(v); pos = c1
            L.append((int(np.nonzero(en > c)[0][0]), np.nonzero((st < c1) & (en > c0))[0].tolist()))
        out[k] = L
    return out


for seed in a.seeds:
    s = pidata.stream(46, a.U, seed)
    for key in s["keys"][:a.nkeys]:
        msgs = [{"role": "user", "content": s["text"]}]
        t = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))
        t += f"The current value of {key} is"
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor([enc["input_ids"]], device=dev); off = enc["offset_mapping"]; T = ids.shape[1]
        nin = R.query_start(tok, t, "What are the current value of each key (", ids)
        AS = all_spans(t, s, off); spans = [sp for _, sp in AS[key]]
        stale_idx = sorted({i for sp in spans[:-1] for i in sp})
        lat = first_tok(s["gold"][key]); stale_set = {first_tok(v) for v in s["hist"][key][:-1]}
        res = dict(seed=seed, key=key, T=T, ambiguous=lat in stale_set)
        for arm in arms:
            with torch.no_grad():
                kind, _, spec = arm.partition(":"); dsts = R.dst_spec(spec or "src", src, nH)   # P29: U:all, OT:L12 ...
                if kind == "U":
                    I, If = R.gated_trace(m, ids, src, a.gate, nin=nin)
                    R.reset(mode="apply", beta=a.beta, dst=dsts, I=I, Ifin=If, probe=src, pout={})
                elif kind == "OT":
                    I = torch.zeros(1, T, T, device=dev)
                    for L in AS.values():
                        for i in range(len(L) - 1): I[0, L[i + 1][0]:, L[i][1]] = 1.0
                    R.reset(mode="apply", beta=a.beta, dst=dsts, I=I, Ifin=I[:, -1].clone(), probe=src, pout={})
                elif arm in ("OH", "OA"):
                    row = torch.zeros(1, T, device=dev); row[0, stale_idx] = 1.0
                    r0 = nin
                    R.reset(mode="apply", beta=a.beta, dst=None if arm == "OA" else src, I=row[:, None].expand(1, T - r0, T).contiguous(),
                            Ioff=r0, Ifin=row, probe=src, pout={})
                else:
                    R.reset(probe=src, pout={})
                lg = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1].float()
                w = torch.cat([R.REG["pout"][l][0] for l in sorted(src)], 0).mean(0)
                R.reset()
            lp = torch.log_softmax(lg, -1); top = int(lg.argmax())
            res[arm] = dict(latest=float(w[spans[-1]].sum()), stale=float(w[stale_idx].sum()), top1_latest=top == lat,
                            top1_stale=top in stale_set and top != lat, lp_latest=float(lp[lat]),
                            lp_stale_max=float(max(lp[x] for x in stale_set)))
        rows.append(res)
        print(seed, key, res["ambiguous"], {k: {q: round(v, 3) if isinstance(v, float) else v for q, v in res[k].items()} for k in arms}, flush=True)
    json.dump(dict(args=vars(a), src={str(k): v for k, v in src.items()}, rows=rows), open(a.out, "w"))
for arm in arms:
    n = len(rows); f = lambda q: sum(r[arm][q] for r in rows) / n
    na = [r for r in rows if not r["ambiguous"]]
    print(arm, f"latest={f('latest'):.3f} stale={f('stale'):.3f} top1_latest(non-amb)={sum(r[arm]['top1_latest'] for r in na) / max(1, len(na)):.3f} "
          f"top1_stale={f('top1_stale'):.3f} (n={n}, non-amb {len(na)})")

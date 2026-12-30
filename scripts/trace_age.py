"""Exploratory (PI DEV seeds only; not preregistered): where does the U trace land, by update age?

Proposition 1 of the paper (latest-value exemption): under the cue gate, row s adds trace to position j only if the context ending
at s matches the context ending within D tokens before j. For a value token of key K's i-th update, that context is K's cue, so
(ideally) only the later mentions p_{i+1..k} of K add trace, and the latest value (no later mention in the study phase; frz) gets none.
Deviations come from other cues sharing a suffix with K's cue (partial-cue leakage), the route of the category-competitor cost.

For each dev stream: the final study-phase trace Ifin (rif.gated_trace, the reference the tests check GPrefix against; gate U,
nin = query start) is summed over each update's value tokens. Reported by `later` = number of later updates of the same key
(0 = latest): mean trace per value, the fraction of values with trace < 1e-6, and the share of all trace mass (excluding the
first `--sinks` positions) that lands on latest values, stale values, and everything else."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, pidata, variants as VAR

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--k", type=int, default=16); ap.add_argument("--U", type=int, default=24); ap.add_argument("--keys", type=int, default=46)
ap.add_argument("--seeds", type=int, nargs="+", required=True); ap.add_argument("--gate", default="ci30d4+frz+csk4")
ap.add_argument("--sinks", type=int, default=4); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
a = ap.parse_args()
assert all(s in range(0, 5) for s in a.seeds), "dev seeds 0-4 only"
tok = AutoTokenizer.from_pretrained(a.model)
if os.environ.get("RIF_AWQ"):
    from std.awq_load import load_awq; m = load_awq(a.model, attn="rif")
else:
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device).eval()
dev = m.get_input_embeddings().weight.device
nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)


def all_spans(t, s, off):   # as scripts/mech_probe.py: key -> [(row of update start, value token indices)] in stream order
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


rows = []; mass = []
for seed in a.seeds:
    s = pidata.stream(a.keys, a.U, seed)
    t = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, tokenize=False,
                                **VAR.tmpl_kwargs(tok, 0))
    enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([enc["input_ids"]], device=dev); off = enc["offset_mapping"]
    nin = R.query_start(tok, t, "What are the current value of each key (", ids)
    with torch.no_grad():
        _, If = R.gated_trace(m, ids, src, a.gate, nin=nin)
    f = If[0].float().cpu(); R.reset()
    AS = all_spans(t, s, off); lat_idx, st_idx = set(), set()
    for k, L in AS.items():
        for i, (_, sp) in enumerate(L):
            later = len(L) - 1 - i; v = float(f[sp].sum())
            rows.append(dict(seed=seed, key=k, i=i, later=later, trace=v))
            (lat_idx if later == 0 else st_idx).update(sp)
    body = f.clone(); body[:a.sinks] = 0; tot = float(body.sum())
    lat = float(body[sorted(lat_idx)].sum()); sta = float(body[sorted(st_idx)].sum())
    mass.append(dict(seed=seed, T=ids.shape[1], total=tot, latest=lat / tot, stale=sta / tot, other=1 - (lat + sta) / tot,
                     sinks=float(f[:a.sinks].sum())))
    print(mass[-1], flush=True)

json.dump(dict(args=vars(a), rows=rows, mass=mass), open(a.out, "w"))
print(f"{'later':>5} {'n':>5} {'mean trace':>11} {'frac<1e-6':>9}")
for L in sorted({r["later"] for r in rows}):
    v = np.array([r["trace"] for r in rows if r["later"] == L])
    print(f"{L:5d} {len(v):5d} {v.mean():11.4f} {(v < 1e-6).mean():9.3f}")
st = [(r["later"], r["trace"]) for r in rows if r["later"] > 0]
from scipy.stats import spearmanr
print("spearman(later, trace | stale) =", round(spearmanr(*zip(*st)).correlation, 3))
print("mass shares (mean over seeds): latest %.4f stale %.3f other %.3f" % tuple(np.mean([[x[q] for x in mass] for q in ("latest", "stale", "other")], 1)))

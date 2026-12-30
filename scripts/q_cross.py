"""Across models: does the probe (PREREG Q, seeds 800-807, unambiguous keys) explain the registered PI-LLM gain of RII?
For each model: gain in 'latest value is the top token' over base for U, the oracle trace in the same 16 heads (OT) and the oracle in all heads (OA),
95% bootstrap over streams (B = 4,000, seed 0); Spearman of each with the registered PI-LLM gain. Descriptive (post hoc, 2026-12-20).
Usage: python scripts/q_cross.py RESULTS_DIR [TAG=PI_GAIN ...]"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
R = sys.argv[1]
PI = dict(q7=.715, q14=.666, q3=.545, gm12=.398, l8=.091, m7=.073, oss20=-.026, q38=-.100, gm4=.063)   # registered PI-LLM gains (main table; oss20: PF form)
PI.update({a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[2:]})
rng = np.random.default_rng(0); out = {}
for t, g in PI.items():
    r = [x for x in json.load(open(f"{R}/Q_{t}.json"))["rows"] if not x["ambiguous"]]; S = sorted({x["seed"] for x in r}); out[t] = {"pi": g}
    for a in ("U", "OT", "OA"):
        D = [np.array([float(x[a]["top1_latest"]) - float(x["base"]["top1_latest"]) for x in r if x["seed"] == s]) for s in S]
        b = [np.concatenate([D[i] for i in rng.integers(0, len(S), len(S))]).mean() for _ in range(4000)]
        out[t][a] = [float(np.concatenate(D).mean()), *map(float, np.percentile(b, [2.5, 97.5]))]
    print(t, f"PI {g:+.3f}", " ".join(f"{a} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for a, v in out[t].items() if a != "pi"))
for a in ("U", "OT", "OA"):
    s = spearmanr([out[t]["pi"] for t in out], [out[t][a][0] for t in out]); print(f"Spearman PI gain vs {a}: {s.statistic:.2f} (p {s.pvalue:.4f}, n {len(out)})")
print("oracle in all heads helps (lower bound > 0):", sum(out[t]["OA"][1] > 0 for t in out), "of", len(out))
json.dump(out, open(f"{R}/Q_cross.json", "w"), indent=1)

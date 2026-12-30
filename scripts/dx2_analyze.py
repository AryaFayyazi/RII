"""Rule DX2 (docs/rii.md), written before its data. Reads DX2_TAG.json (dev_profile.py) and MS_TAG.json (mark_stats.py).
Candidates: U with 64 / all heads, gates nm and cn with 64 / all heads. One configuration for all models:
 (1) safety: averaged over the five models its gate marks no more FC latest objects and no more HotpotQA tokens than the gate of record;
 (2) share of probes with the latest value on top >= U - 0.05 on Qwen3-8B, and >= base on each of the new four;
 (3) the highest mean share over the new four (ties: higher mean margin, then fewer heads), which must exceed base's mean by >= 0.10 and U's.
Usage: dx2_analyze.py RESULTS_DIR"""
import json, sys
import numpy as np
NEW, REF = ["q38", "muse30", "gm4", "oss20"], "q3"; D = sys.argv[1]; X, N = "ci30d4+nm+frz+csk4", "ci30d4+cn+frz+csk4"; HD = {"src": 16, "top64": 64, "all": 10**6}
R = {t: [r for r in json.load(open(f"{D}/DX2_{t}.json"))["rows"] if not r["ambiguous"]] for t in NEW + [REF]}; M = {t: json.load(open(f"{D}/MS_{t}.json")) for t in NEW + [REF]}
top = lambda t, a: float(np.mean([24 in r[a]["top"] for r in R[t]])); mar = lambda t, a: float(np.mean([r[a]["lp"][-1] - max(r[a]["lp"][:-1]) for r in R[t]]))
arms = [a for a, v in R["q38"][0].items() if isinstance(v, dict) and "lp" in v]; print("probes", {t: len(R[t]) for t in R}); print(f"{'arm':34s}", *[f"{t:>14s}" for t in NEW + [REF]], "   mean of new four")
for a in arms: print(f"{a:34s}", *[f"{top(t, a):.3f}/{mar(t, a):+6.2f}" for t in NEW + [REF]], f"   {np.mean([top(t, a) for t in NEW]):.3f} / {np.mean([mar(t, a) for t in NEW]):+.2f}")
mark = lambda t, k, g: float(np.mean(np.array(M[t][f"{k}|{g}"]) >= 1)); KS = ["FC overridden objects", "FC latest objects", "FC other facts, tokens", "PI outdated values", "PI latest values", "HotpotQA tokens"]
for k in KS: print(f"{k:26s}", {g: " ".join(f"{mark(t, k, g):.3f}" for t in NEW + [REF]) + f" | {np.mean([mark(t, k, g) for t in NEW + [REF]]):.3f}" for g in ("model", "cn", "nm")})
am = lambda k, g: np.mean([mark(t, k, g) for t in NEW + [REF]]); safe = {g: bool(am("FC latest objects", g) <= am("FC latest objects", "model") and am("HotpotQA tokens", g) <= am("HotpotQA tokens", "model")) for g in ("model", "cn", "nm")}; print("safety:", safe)
U = "U:80:src"; cand = []
for a in arms:
    p = a.split(":")
    if p[0] != "U" or a == U: continue
    g = "model" if len(p) == 3 else "nm" if p[3] == X else "cn"; c = (safe[g], top(REF, a) >= top(REF, U) - .05, all(top(t, a) >= top(t, "base") for t in NEW)); print(f"{a:34s} safe {c[0]}  reference {c[1]}  never below base {c[2]}")
    if all(c): cand.append((np.mean([top(t, a) for t in NEW]), np.mean([mar(t, a) for t in NEW]), -HD[p[2]], a))
mean = lambda a: np.mean([top(t, a) for t in NEW]); b = max(cand, default=None)
print("RULE DX2:", b[3] if b and b[0] >= mean("base") + .10 and b[0] > mean(U) else "no candidate; the limitation stands")

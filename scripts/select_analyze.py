"""Analysis of PREREGISTRATION SEL (docs/rii.md), fixed before the test contexts ran. Usage: select_analyze.py OUT.json TAG=FILE,FILE,... ...
Accuracy per arm on all, changed and kept questions; paired differences with 95% intervals (contexts resampled within each update share, 10,000 draws); mean over models."""
import json, sys
import numpy as np
ARMS = ["base", "rii", "ans", "super", "rel", "ent"]; PAIRS = [("rii", "base"), ("ans", "base"), ("ans", "rii"), ("super", "base"), ("super", "ans"), ("rel", "base"), ("rel", "ans"), ("ent", "base"), ("ent", "ans")]
KIND = dict(all=lambda r: True, changed=lambda r: r["cat"] == "changed", kept=lambda r: r["cat"] == "kept"); out = {}; D = {}
for s in sys.argv[2:]:
    t, fs = s.split("=", 1); D[t] = [r for f in fs.split(",") for r in json.load(open(f))["rows"]]; assert len({(r["ctx"], r["i"]) for r in D[t]}) == len(D[t]) == 1440, (t, len(D[t]))
ctx = sorted({(r["p"], r["ctx"]) for r in next(iter(D.values()))}); P = sorted({p for p, _ in ctx}); rng = np.random.default_rng(0); idx = np.concatenate([np.array([i for i, c in enumerate(ctx) if c[0] == p])[rng.integers(0, 4, (10000, 4))] for p in P], 1)
def tab(rows, k): return {a: np.array([[sum(r["ok"][a] for r in rows if r["ctx"] == c and KIND[k](r)), sum(r["ctx"] == c and KIND[k](r) for r in rows)] for _, c in ctx], float) for a in ARMS}
T = {t: {k: tab(r, k) for k in KIND} for t, r in D.items()}; acc = lambda x: x[..., 0].sum(-1) / x[..., 1].sum(-1)
for k in KIND:
    A = {t: {a: acc(T[t][k][a]) for a in ARMS} for t in T}; B = {t: {a: acc(T[t][k][a][idx]) for a in ARMS} for t in T}
    A["mean"], B["mean"] = ({a: np.mean([X[t][a] for t in T], 0) for a in ARMS} for X in (A, B))
    for t in A:
        out[f"{t}/{k}"] = dict(acc={a: float(A[t][a]) for a in ARMS}, diff={f"{x}-{y}": [float(A[t][x] - A[t][y]), *np.percentile(B[t][x] - B[t][y], [2.5, 97.5]).tolist()] for x, y in PAIRS})
        print(f"{t:5s} {k:8s} " + " ".join(f"{a} {A[t][a]:.3f}" for a in ARMS) + "\n      " + "  ".join(f"{n} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for n, v in out[f'{t}/{k}']["diff"].items()))
for p in P: print("p", p, {a: round(float(np.mean([np.mean([r["ok"][a] for r in D[t] if r["p"] == p]) - np.mean([r["ok"]["base"] for r in D[t] if r["p"] == p]) for t in D])), 3) for a in ARMS[1:]}); out[f"p{p}"] = {a: float(np.mean([np.mean([r["ok"][a] - r["ok"]["base"] for r in D[t] if r["p"] == p]) for t in D])) for a in ARMS[1:]}
for t in D: out[f"{t}/trace"] = {a: dict(share=float(np.mean([r["share"][a] for r in D[t]])), kept_marked=float(np.mean([r["on_gold"][a] >= 1 for r in D[t] if r["cat"] == "kept"])), changed_marked=float(np.mean([r["on_gold"][a] >= 1 for r in D[t] if r["cat"] == "changed"]))) for a in ARMS[1:]}; print(t, out[f"{t}/trace"])
json.dump(out, open(sys.argv[1], "w"), indent=1)

"""Analysis of PREREGISTRATION NS (docs/rii.md): RII without the sink rule (gate ci30d4+frz) against the rows of record, same streams and contexts.
Intervals: 95% bootstrap over streams / contexts (10,000 draws, seed 0). Usage: ns_analyze.py OUT.json TAG:PI_REC:PI_NEW:FF_REC:FF_NEW ..."""
import json, sys
import numpy as np
U, N = "g:ci30d4+frz+csk4:80:src:q", "g:ci30d4+frz:80:src:q"; MARGIN = dict(pi=-0.10, changed=-0.05, stable=-0.05)
J = lambda f: json.load(open(f))["rows"]


def ci(num, den, rng):
    """num, den: arrays per cluster; ratio of sums."""
    i = rng.integers(0, len(num), (10000, len(num))); return [float(num.sum() / den.sum()), *np.percentile(num[i].sum(1) / den[i].sum(1), [2.5, 97.5]).tolist()]


out = {}; rng = np.random.default_rng(0)
for spec in sys.argv[2:]:
    t, pr, pn, fr, fn = spec.split(":"); out[t] = {}
    a = {(r["seed"], r["arm"]): r["acc"] for r in J(pr)} | {(r["seed"], r["arm"]): r["acc"] for r in J(pn) if r["arm"] == N}
    S = sorted({s for s, x in a if x == N}); assert all((s, U) in a and (s, "base") in a for s in S), t
    g = lambda x: np.array([a[s, x] for s in S]); one = np.ones(len(S))
    out[t]["pi"] = dict(n=len(S), base=g("base").mean(), rii=g(U).mean(), nosink=g(N).mean(), diff=ci(g(N) - g(U), one, rng), gain=ci(g(N) - g("base"), one, rng))
    b = {(r["ctx"], r["i"], r["arm"]): r for r in J(fr)} | {(r["ctx"], r["i"], r["arm"]): r for r in J(fn) if r["arm"] == N}
    for kind in ("changed", "stable"):
        q = [(c, i) for c, i, x in b if x == N and not b[c, i, x].get("rm") and b[c, i, x]["conflict"] == (kind == "changed")]; C = sorted({c for c, _ in q})
        s = lambda x: np.array([sum(b[c, i, x]["ok"] for c_, i in q if c_ == c) for c in C], float); d = np.array([sum(c_ == c for c_, _ in q) for c in C], float)
        out[t][kind] = dict(n=len(q), base=s("base").sum() / d.sum(), rii=s(U).sum() / d.sum(), nosink=s(N).sum() / d.sum(), diff=ci(s(N) - s(U), d, rng), gain=ci(s(N) - s("base"), d, rng))
    for k, v in out[t].items():
        v["noninferior"] = v["diff"][1] > MARGIN[k]
        print(f"{t:7s} {k:8s} n={v['n']:4d} base {v['base']:.3f} RII {v['rii']:.3f} no sink rule {v['nosink']:.3f} | difference {v['diff'][0]:+.3f} [{v['diff'][1]:+.3f}, {v['diff'][2]:+.3f}] within margin: {v['noninferior']}")
for k in MARGIN:
    print(k, "mean difference", round(float(np.mean([out[t][k]["diff"][0] for t in out])), 4), "| non-inferior in", sum(out[t][k]["noninferior"] for t in out), "of", len(out))
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)

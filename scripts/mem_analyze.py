"""Analysis of PREREGISTRATIONS MC (MemConflict) and RW (rewriting) in docs/rii.md, on files of scripts/mem_run.py.
Clusters: simulated users (chat) or contexts (fc). Per model the paired difference of accuracies; pooled = unweighted mean of the models' differences, with the
same clusters resampled in every model (10,000 draws, seed 0). Usage: mem_analyze.py OUT.json TAG=FILE ..."""
import json, sys
import numpy as np
F = {}; out = {}; rng = np.random.default_rng(0)
for s in sys.argv[2:]: t, f = s.split("=", 1); F[t] = json.load(open(f))
kinds = ["changed", "stable", "all"]
arm_of = lambda d: {"base": next(x for x in d if x in ("fbase", "base")), "rii": next((x for x in d if x.startswith(("fg:", "g:"))), None), "rw": "rw" if "rw" in d else None}
users = sorted({r["user"] for d in F.values() for r in d["rows"]}); ix = {u: n for n, u in enumerate(users)}; W = rng.integers(0, len(users), (10000, len(users)))


def cnt(rows, arm, kind, key="ok"):
    n, k = np.zeros(len(users)), np.zeros(len(users))
    for r in rows:
        if r["arm"] == arm and kind in (r["kind"], "all"): n[ix[r["user"]]] += 1; k[ix[r["user"]]] += r[key]
    return k, n


pool = {}
for t, d in F.items():
    A = arm_of(sorted({r["arm"] for r in d["rows"]})); out[t] = {}
    for kind in kinds:
        v = {x: cnt(d["rows"], y, kind) for x, y in A.items() if y}; o = {x: cnt(d["rows"], y, kind, "old")[0].sum() / v[x][1].sum() for x, y in A.items() if y}
        assert all((v[x][1] == v["base"][1]).all() for x in v), t; n = v["base"][1]; e = dict(n=int(n.sum()), acc={x: v[x][0].sum() / n.sum() for x in v}, old=o)
        for x, y in (("rii", "base"), ("rw", "base"), ("rii", "rw")):
            if x in v and y in v:
                D = v[x][0] - v[y][0]; bs = D[W].sum(1) / n[W].sum(1); e[f"{x}-{y}"] = [D.sum() / n.sum(), *np.percentile(bs, [2.5, 97.5])]; pool.setdefault((kind, f"{x}-{y}"), []).append((D.sum() / n.sum(), bs))
        out[t][kind] = e
        print(f"{t:6s} {kind:8s} n={e['n']:4d} " + " ".join(f"{x} {e['acc'][x]:.3f} (old {o[x]:.3f})" for x in e["acc"]) + " | " + " ".join(f"{k} {e[k][0]:+.3f} [{e[k][1]:+.3f}, {e[k][2]:+.3f}]" for k in e if "-" in k))
    c = d["ctx"]; sec = lambda y: [float(np.mean([r[q] for r in c if r["arm"] == y])) for q in ("prefix_sec", "answer_sec")]
    out[t]["cost"] = {x: sec(y) for x, y in A.items() if y} | dict(T=float(np.mean([r["T"] for r in c if r["arm"] == A["base"]])))
    if A["rw"]: rw = [r for r in c if r["arm"] == "rw"]; out[t]["cost"]["rewrite"] = dict(sec=float(np.mean([r["rw_sec"] for r in rw])), tokens=float(np.mean([r["rw_tokens"] for r in rw])), cut=sum(r["rw_cut"] for r in rw), n=len(rw))
    print(t, "cost", {k: ([round(z, 1) for z in v] if isinstance(v, list) else v) for k, v in out[t]["cost"].items()})
out["pooled"] = {}
for (kind, k), v in pool.items():
    if len(v) == len(F): b = np.mean([x[1] for x in v], 0); out["pooled"][f"{kind} {k}"] = [float(np.mean([x[0] for x in v])), *np.percentile(b, [2.5, 97.5]).tolist()]; print("POOLED", kind, k, "%+.3f [%+.3f, %+.3f]" % tuple(out["pooled"][f"{kind} {k}"]))
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)

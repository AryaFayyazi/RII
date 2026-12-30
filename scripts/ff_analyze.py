"""FC-fresh analysis: per-arm accuracy on conflict / static / re-mentioned-static (rm) questions and paired differences
with a cluster bootstrap over contexts (resample contexts with replacement, 10,000 draws, 95% percentile CI).
Usage: ff_analyze.py FILE [FILE ...] --ref ARM --vs ARM [ARM ...] [--split test]"""
import argparse, json, collections
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--ref", required=True)
ap.add_argument("--vs", nargs="+", default=[]); ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--ctx", type=int, nargs="*", default=None); a = ap.parse_args()
rows = [r for f in a.files for r in json.load(open(f))["rows"] if a.ctx is None or r["ctx"] in a.ctx]
CAT = {"conflict": lambda r: r["conflict"] and not r.get("rm"), "static": lambda r: not r["conflict"] and not r.get("rm"),
       "rm": lambda r: bool(r.get("rm")), "overall": lambda r: not r.get("rm")}
# acc[arm][cat][ctx] = (n_ok, n)
acc = collections.defaultdict(lambda: collections.defaultdict(dict)); seen = set()
for r in rows:
    k = (r["arm"], r["ctx"], r["i"])
    if k in seen: continue
    seen.add(k)
    for c, f in CAT.items():
        if f(r):
            o, n = acc[r["arm"]][c].get(r["ctx"], (0, 0)); acc[r["arm"]][c][r["ctx"]] = (o + r["ok"], n + 1)
rng = np.random.default_rng(0)
for arm in [a.ref] + a.vs:
    s = " ".join(f"{c}={sum(o for o, _ in acc[arm][c].values()) / max(1, sum(n for _, n in acc[arm][c].values())):.3f}"
                 f"(n={sum(n for _, n in acc[arm][c].values())})" for c in CAT)
    print(f"{arm:16s} {s}  contexts={len(acc[arm]['overall'])}")
for arm in a.vs:
    for c in CAT:
        cs = sorted(set(acc[a.ref][c]) & set(acc[arm][c]))
        if not cs: continue
        R = np.array([acc[a.ref][c][x] for x in cs], float); V = np.array([acc[arm][c][x] for x in cs], float)
        d = R[:, 0].sum() / R[:, 1].sum() - V[:, 0].sum() / V[:, 1].sum()
        idx = rng.integers(0, len(cs), (a.B, len(cs)))
        bs = R[idx, 0].sum(1) / R[idx, 1].sum(1) - V[idx, 0].sum(1) / V[idx, 1].sum(1)
        w = sum(R[i, 0] / R[i, 1] > V[i, 0] / V[i, 1] for i in range(len(cs))); l = sum(R[i, 0] / R[i, 1] < V[i, 0] / V[i, 1] for i in range(len(cs)))
        print(f"{a.ref} - {arm} [{c}]: {d:+.3f}  95% CI [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}]  "
              f"(contexts={len(cs)}; ctx wins {w}, losses {l})")

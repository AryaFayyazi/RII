"""Harm analysis (rii_harm.py outputs): accuracy per arm and paired difference arm - ref with a 95% percentile bootstrap CI
over items (10,000 draws). Non-inferiority (confirmation prereg F): CI lower bound of (arm - ref) > -margin.
Usage: harm_analyze.py FILE --ref base --vs ARM [ARM ...] [--margin 0.05]"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--ref", default="base")
ap.add_argument("--vs", nargs="+", required=True); ap.add_argument("--margin", type=float, default=0.05)
ap.add_argument("--B", type=int, default=10000); a = ap.parse_args()
rows = json.load(open(a.file))["rows"]; rng = np.random.default_rng(0)
for arm in a.vs:
    rr = [r for r in rows if a.ref in r and arm in r]
    R = np.array([float(r[a.ref]["ok"]) for r in rr]); V = np.array([float(r[arm]["ok"]) for r in rr]); n = len(rr)
    d = V - R; idx = rng.integers(0, n, (a.B, n)); bs = d[idx].mean(1); lo, hi = np.quantile(bs, [.025, .975])
    print(f"{a.file.split('/')[-1]}: {a.ref}={R.mean():.3f} {arm}={V.mean():.3f} diff={d.mean():+.3f} 95% CI [{lo:+.3f}, {hi:+.3f}] "
          f"n={n} (arm-only correct {int(((V == 1) & (R == 0)).sum())}, ref-only correct {int(((V == 0) & (R == 1)).sum())}) "
          f"non-inferior(margin {a.margin}): {'YES' if lo > -a.margin else 'NO'}")

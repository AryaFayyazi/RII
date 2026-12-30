"""Paired bootstrap for the C4 harm checks: (arm - base) per item; non-inferior if the CI lower bound > -margin."""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--arm", default="rii:20:src")
ap.add_argument("--margin", type=float, default=0.03); ap.add_argument("--B", type=int, default=10000)
a = ap.parse_args()
rng = np.random.default_rng(0)
for f in a.files:
    d = json.load(open(f)); rows = d["rows"]; task = d["args"]["task"]
    for metric in (["ok", "f1"] if task == "hotpot" else ["ok"]):
        x = np.array([float(r[a.arm][metric]) - float(r["base"][metric]) for r in rows])
        bs = x[rng.integers(0, len(x), (a.B, len(x)))].mean(1); lo, hi = np.quantile(bs, [.025, .975])
        b = np.mean([float(r["base"][metric]) for r in rows]); m = np.mean([float(r[a.arm][metric]) for r in rows])
        print(f"{task:7s} {metric:3s} n={len(x)} base={b:.3f} {a.arm}={m:.3f} diff={x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] "
              f"changed={int((x != 0).sum())}  {'NON-INFERIOR' if lo > -a.margin else 'not shown non-inferior'}")

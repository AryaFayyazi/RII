"""P29 step A -> destination layers (rule fixed in docs/rii.md before any P29 data).
Reads a mech_probe output with arms base and OT:L<l>; ranks layers by the mean gain (over base) in the readout margin
lp(latest) - max lp(stale), over non-ambiguous queries; prints 'L<a>.<b>' for the top --n layers (best first).
--report prints the full table to stderr."""
import argparse, json, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--n", type=int, default=2); ap.add_argument("--report", action="store_true")
a = ap.parse_args()
R = [r for r in json.load(open(a.file))["rows"] if not r["ambiguous"]]
mg = lambda r, k: r[k]["lp_latest"] - r[k]["lp_stale_max"]
layers = sorted(int(k[4:]) for k in R[0] if k.startswith("OT:L"))
gain = {l: float(np.mean([mg(r, f"OT:L{l}") - mg(r, "base") for r in R])) for l in layers}
top1 = {l: float(np.mean([r[f"OT:L{l}"]["top1_latest"] for r in R])) for l in layers}
best = sorted(layers, key=lambda l: -gain[l])[:a.n]
if a.report:
    print(f"n={len(R)} non-ambiguous queries; base top1_latest {np.mean([r['base']['top1_latest'] for r in R]):.3f}", file=sys.stderr)
    for k in [x for x in R[0] if x not in ("seed", "key", "T", "ambiguous") and not x.startswith("OT:L")]:
        print(f"  {k:8s} margin gain {np.mean([mg(r, k) - mg(r, 'base') for r in R]):+.3f}  top1_latest {np.mean([r[k]['top1_latest'] for r in R]):.3f}", file=sys.stderr)
    for l in sorted(layers, key=lambda l: -gain[l]): print(f"  OT:L{l:<3d} margin gain {gain[l]:+.3f}  top1_latest {top1[l]:.3f}", file=sys.stderr)
print("L" + ".".join(str(l) for l in best))

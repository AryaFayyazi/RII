"""PREREGISTRATION O analysis (written before any O data exists): PI dose-response, base vs arm, over update levels.
Input: pi_run.py outputs with rows {seed, U (updates per key), arm, acc}. Paired over seeds (the same stream for both arms).
O1: mean over levels of (arm - ref) accuracy.   O2: decay slope (OLS of accuracy on log2 U, per arm) arm - ref.
O3: (arm - ref) at the largest level.            95% CIs: bootstrap over seeds (B=10000, seed 0), levels kept together."""
import argparse, json, math, random
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--ref", required=True)
ap.add_argument("--arm", required=True); ap.add_argument("--B", type=int, default=10000); a = ap.parse_args()
acc = {}
for f in a.files:
    for r in json.load(open(f))["rows"]: acc[(r["arm"], r["U"], r["seed"])] = r["acc"]
levels = sorted({u for (_, u, _) in acc}); seeds = sorted({s for (_, _, s) in acc})
assert all((x, u, s) in acc for x in (a.ref, a.arm) for u in levels for s in seeds), "missing (arm, level, seed) cells"
xs = [math.log2(u) for u in levels]; xm = sum(xs) / len(xs)
def slope(ys): return sum((x - xm) * (y - sum(ys) / len(ys)) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
def stats(S):
    m = {x: [sum(acc[(x, u, s)] for s in S) / len(S) for u in levels] for x in (a.ref, a.arm)}
    return (sum(m[a.arm]) / len(levels) - sum(m[a.ref]) / len(levels), slope(m[a.arm]) - slope(m[a.ref]),
            m[a.arm][-1] - m[a.ref][-1], m)
est = stats(seeds); rng = random.Random(0); bs = [stats([rng.choice(seeds) for _ in seeds])[:3] for _ in range(a.B)]
ci = lambda i: (sorted(b[i] for b in bs)[int(0.025 * a.B)], sorted(b[i] for b in bs)[int(0.975 * a.B) - 1])
print("levels", levels, "seeds", len(seeds))
for x in (a.ref, a.arm): print(f"{x[:40]:40s}", " ".join(f"U{u}={v:.3f}" for u, v in zip(levels, est[3][x])), f"slope/log2U={slope(est[3][x]):+.3f}")
for i, name in enumerate(["O1 mean over levels (arm-ref)", "O2 slope (arm-ref)", f"O3 at U={levels[-1]} (arm-ref)"]):
    lo, hi = ci(i); print(f"{name}: {est[i]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

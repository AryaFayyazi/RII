"""Analysis for PREREGISTRATION Q (mechanism probe with oracle arms; files from scripts/mech_probe.py, one per model).
share = latest / (latest + stale) of the source heads' attention at the readout position (per query).
Pooled statistics weight models equally (mean of per-model means). CIs: bootstrap over seeds (streams) within each model,
stratified by model (B=10000). top-1 statistics exclude 'ambiguous' keys.
  Q1  pooled share, U - base            (lo > 0)
  Q2  per-model share, U - base         (lo > 0, each model)
  Q3  pooled top1_latest, OT - base     (lo > 0)
Secondary (no bars): per-model table of share / top1_latest / top1_stale for every arm; U gain as a fraction of the OT gain."""
import argparse, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
rng = np.random.default_rng(a.seed)


def share(r, arm): x = r[arm]; return x["latest"] / max(x["latest"] + x["stale"], 1e-9)


M = {}   # model -> {seed: list of rows}
for f in a.files:
    d = json.load(open(f)); name = os.path.basename(f).replace(".json", "")
    for r in d["rows"]: M.setdefault(name, {}).setdefault(r["seed"], []).append(r)
arms = [k for k in ("base", "U", "OT", "OH", "OA") if k in next(iter(next(iter(M.values())).values()))[0]]


def stat(rows, fn):
    v = [fn(r) for r in rows if fn(r) is not None]; return float(np.mean(v)) if v else float("nan")


def boot(fn):
    """fn(rows) -> scalar per model; returns per-model point estimates, per-model bootstrap draws, pooled point and draws."""
    pts, draws = {}, {}
    for mname, S in M.items():
        seeds = sorted(S); pts[mname] = fn([r for s in seeds for r in S[s]])
        idx = rng.integers(0, len(seeds), size=(a.B, len(seeds)))
        draws[mname] = np.array([fn([r for j in row for r in S[seeds[j]]]) for row in idx])
    return pts, draws, float(np.mean(list(pts.values()))), np.mean(np.stack(list(draws.values())), 0)


def ci(x): return np.percentile(x, 2.5), np.percentile(x, 97.5)


d_share = lambda rows: stat(rows, lambda r: share(r, "U") - share(r, "base"))
na = lambda arm: (lambda r: None if r["ambiguous"] else float(r[arm]["top1_latest"]))
d_oh = lambda rows: stat(rows, lambda r: None if r["ambiguous"] else float(r["OT"]["top1_latest"]) - float(r["base"]["top1_latest"]))

print("models:", {k: (len(v), sum(len(x) for x in v.values())) for k, v in M.items()}, "(seeds, queries)")
pts, draws, P, PD = boot(d_share); lo, hi = ci(PD)
print(f"Q1 pooled share U-base: {P:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  {'PASS' if lo > 0 else 'FAIL'}")
for mname in M:
    lo, hi = ci(draws[mname]); print(f"Q2 {mname:28s} share U-base: {pts[mname]:+.3f} [{lo:+.3f}, {hi:+.3f}]  {'PASS' if lo > 0 else 'FAIL'}")
if "OT" in arms:
    pts3, draws3, P3, PD3 = boot(d_oh); lo, hi = ci(PD3)
    print(f"Q3 pooled top1_latest OT-base: {P3:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  {'PASS' if lo > 0 else 'FAIL'}")
print("\nSecondary (per model; top1 on non-ambiguous keys):")
for mname, S in M.items():
    rows = [r for s in S.values() for r in s]; nn = [r for r in rows if not r["ambiguous"]]
    line = [f"{mname:28s} n={len(rows)} amb={len(rows) - len(nn)}"]
    for arm in arms:
        line.append(f"{arm}: share {np.mean([share(r, arm) for r in rows]):.3f} lat {np.mean([r[arm]['latest'] for r in rows]):.3f} "
                    f"stl {np.mean([r[arm]['stale'] for r in rows]):.3f} top1 {np.mean([r[arm]['top1_latest'] for r in nn]):.3f} "
                    f"stale1 {np.mean([r[arm]['top1_stale'] for r in nn]):.3f}")
    if "OT" in arms and "U" in arms:
        g_u = np.mean([r["U"]["top1_latest"] - r["base"]["top1_latest"] for r in nn])
        g_o = np.mean([r["OT"]["top1_latest"] - r["base"]["top1_latest"] for r in nn])
        line.append(f"U gain {g_u:+.3f} / OT gain {g_o:+.3f}" + (f" = {g_u / g_o:.2f}" if abs(g_o) > 1e-9 else ""))
    print("\n   ".join(line))

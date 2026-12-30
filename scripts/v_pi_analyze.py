"""PI paired analysis pooled over models (PREREGISTRATION V; written before any V data).
Each --pair FILE_REF::ARM_REF::FILE_ARM::ARM is one model's comparison (arm - ref), matched on (seed, U) streams; the two sides may
come from different pi_run.py output files (e.g. U without instruction vs base with instruction). Strict accuracy (acc field).
Statistic: mean over models of the per-model mean paired difference (equal model weights). 95% CI: bootstrap over streams within
each model, stratified (B=10000). --U restricts the update level (default 24). Per-model differences printed as well."""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--pair", nargs="+", required=True); ap.add_argument("--U", type=int, default=24)
ap.add_argument("--B", type=int, default=10000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--bar", type=float, default=0.0)
a = ap.parse_args(); rng = np.random.default_rng(a.seed)


def load(f, arm):
    d = {(r["seed"], r["U"]): r["acc"] for r in json.load(open(f))["rows"] if r["arm"] == arm and r["U"] == a.U}
    assert d, (f, arm); return d


diffs = []
for spec in a.pair:
    fr, ar, fa, aa = spec.split("::"); R, A = load(fr, ar), load(fa, aa)
    assert set(R) == set(A), (spec, sorted(set(R) ^ set(A)))
    k = sorted(R); d = np.array([A[x] - R[x] for x in k]); diffs.append(d)
    print(f"  {fa.split('/')[-1]}::{aa} - {fr.split('/')[-1]}::{ar}: ref {np.mean([R[x] for x in k]):.3f} arm {np.mean([A[x] for x in k]):.3f} "
          f"diff {d.mean():+.3f} (n={len(d)}; wins {(d > 0).sum()}, ties {(d == 0).sum()}, losses {(d < 0).sum()})")
pt = float(np.mean([d.mean() for d in diffs]))
bs = np.mean([d[rng.integers(0, len(d), (a.B, len(d)))].mean(1) for d in diffs], 0)
lo, hi = np.percentile(bs, [2.5, 97.5])
print(f"pooled (equal model weights) arm - ref: {pt:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  bar lo > {a.bar:+.2f}: {'PASS' if lo > a.bar else 'FAIL'}")

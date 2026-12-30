"""BABILong paired analysis (PREREGISTRATION V; written before any V data). Each --pair FILE::REF::ARM is one model's
babilong_run.py output. Rows are matched on (len, item). --subset: conflict (qa1 rows whose queried person had an earlier, different
location), static (qa1 rows with no such earlier location), all. Strata = (model, length); statistic = mean over strata of the
per-stratum mean paired difference (arm - ref) in official compare_answers accuracy. 95% CI: cluster bootstrap over items within
each model (an item keeps all its lengths together, because BABILong embeds the same bAbI story at every length), stratified by
model, B=10000. Also prints per-stratum accuracies and old-location answer rates."""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--pair", nargs="+", required=True)
ap.add_argument("--subset", default="all", choices=["conflict", "static", "all"]); ap.add_argument("--bar", type=float, default=0.0)
ap.add_argument("--B", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); rng = np.random.default_rng(a.seed)
keep = {"all": lambda r: True, "conflict": lambda r: r.get("conflict") is True, "static": lambda r: r.get("conflict") is False}[a.subset]
models = []
for spec in a.pair:
    f, ref, arm = spec.split("::"); rows = json.load(open(f))["rows"]
    R = {(r["len"], r["item"]): r for r in rows if r["arm"] == ref and keep(r)}
    A = {(r["len"], r["item"]): r for r in rows if r["arm"] == arm and keep(r)}
    assert set(R) == set(A) and R, (spec, len(R), len(A))
    lens = sorted({k[0] for k in R}); items = sorted({k[1] for k in R})
    D = {L: {it: float(A[(L, it)]["ok"]) - float(R[(L, it)]["ok"]) for it in items if (L, it) in R} for L in lens}
    for L in lens:
        ks = [(L, it) for it in items if (L, it) in R]
        print(f"  {f.split('/')[-1]} {L}: n={len(ks)} ref {np.mean([R[k]['ok'] for k in ks]):.3f} arm {np.mean([A[k]['ok'] for k in ks]):.3f} "
              f"diff {np.mean(list(D[L].values())):+.3f} | old ref {np.mean([R[k]['old'] for k in ks]):.3f} arm {np.mean([A[k]['old'] for k in ks]):.3f}")
    models.append((items, D))
pt = float(np.mean([np.mean(list(D[L].values())) for items, D in models for L in D]))
draws = []
for items, D in models:
    idx = rng.integers(0, len(items), (a.B, len(items)))
    per = []
    for L in D:
        v = np.array([D[L].get(it, np.nan) for it in items]); x = v[idx]
        per.append(np.nanmean(x, 1))
    draws.append(np.stack(per, 1))          # [B, n_lengths]
bs = np.concatenate(draws, 1).mean(1)
lo, hi = np.percentile(bs, [2.5, 97.5])
print(f"pooled over {sum(d.shape[1] for d in draws)} strata ({a.subset}) arm - ref: {pt:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
      f"bar lo > {a.bar:+.2f}: {'PASS' if lo > a.bar else 'FAIL'}")

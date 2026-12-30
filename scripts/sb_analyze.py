"""StateBench paired analysis pooled over models (written before any StateBench TEST data exist; PREREG SB).

Each --pair FILE::REF::ARM is one model's statebench_run.py output. Rows are matched on example_id and restricted to --family
(complexity) and optionally --formats / --strata. Statistic: mean over all selected rows of (arm - ref) multiple-choice
correctness. 95% CI: cluster bootstrap with source traces (source_example_id) as clusters, resampled with replacement within
each model (B = 10,000, seed 0). Per-model, per-format and per-stratum differences are printed (descriptive). --bar X prints
PASS iff the lower bound > X."""
import argparse, json, random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--pair", nargs="+", required=True); ap.add_argument("--family", required=True)
ap.add_argument("--formats", nargs="*", default=None); ap.add_argument("--strata", nargs="*", default=None)
ap.add_argument("--B", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bar", type=float, default=None); a = ap.parse_args()


def keep(r):
    return (r["complexity"] == a.family and (a.formats is None or r["formatter"] in a.formats)
            and (a.strata is None or r["stratum"] in a.strata))


models, allrows = [], []
for spec in a.pair:
    f, ref, arm = spec.split("::"); rows = [r for r in json.load(open(f))["rows"] if keep(r)]
    assert rows, spec
    ids = [(r["cfg"], r["example_id"]) for r in rows]; assert len(ids) == len(set(ids)), "duplicate rows"  # example_id is shared across formats
    cl = defaultdict(lambda: [0.0, 0])
    for r in rows:
        d = float(r[arm]["ok"]) - float(r[ref]["ok"]); c = cl[r["source_example_id"]]; c[0] += d; c[1] += 1
        allrows.append((spec, r["formatter"], r["stratum"], d, float(r[ref]["ok"]), float(r[arm]["ok"])))
    cl = list(cl.values()); models.append(cl); n = len(rows)
    print(f"{spec}: n={n} traces={len(cl)} ref={sum(float(r[ref]['ok']) for r in rows) / n:.3f} "
          f"arm={sum(float(r[arm]['ok']) for r in rows) / n:.3f} diff={sum(c[0] for c in cl) / n:+.3f}")
for key, name in ((1, "format"), (2, "stratum")):
    g = defaultdict(list)
    for x in allrows: g[x[key]].append(x)
    for k, v in sorted(g.items()):
        print(f"  {name} {k}: n={len(v)} ref={sum(x[4] for x in v) / len(v):.3f} arm={sum(x[5] for x in v) / len(v):.3f} "
              f"diff={sum(x[3] for x in v) / len(v):+.3f}")
tot = sum(c[0] for cl in models for c in cl); n = sum(c[1] for cl in models for c in cl); est = tot / n
rng = random.Random(a.seed); bs = []
for _ in range(a.B):
    s = m = 0
    for cl in models:
        for _ in cl:
            c = rng.choice(cl); s += c[0]; m += c[1]
    bs.append(s / m)
bs.sort(); lo, hi = bs[int(0.025 * a.B)], bs[int(0.975 * a.B) - 1]
v = "" if a.bar is None else f"  bar lo > {a.bar:+.2f}: {'PASS' if lo > a.bar else 'FAIL'}"
print(f"POOLED {a.family} arm - ref = {est:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  n={n} models={len(models)}{v}")

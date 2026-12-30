"""FC-synth paired analysis pooled over models (written for PREREGISTRATION K, before any K data exist).

Each --pair FILE::REF::ARM is one model's fcfresh_run.py output. Questions are matched on (ctx, i); --cats selects categories
(conflict: r["conflict"] and not rm; static: not conflict and not rm; rm: r["rm"]). Statistic: mean over all selected questions of
(arm - ref) ok. 95% CI: cluster bootstrap with contexts as clusters, resampled with replacement within each model (stratified;
the number of contexts per model fixed). Per-model differences are printed as well."""
import argparse, json, random

ap = argparse.ArgumentParser()
ap.add_argument("--pair", nargs="+", required=True); ap.add_argument("--cats", nargs="+", required=True,
                                                                     choices=["conflict", "static", "rm"])
ap.add_argument("--B", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()


def cat(r):
    return "rm" if r.get("rm") else ("conflict" if r["conflict"] else "static")


strata = []
for spec in a.pair:
    f, ref, arm = spec.split("::"); rows = json.load(open(f))["rows"]
    R = {(r["ctx"], r["i"]): float(r["ok"]) for r in rows if r["arm"] == ref and cat(r) in a.cats}
    A = {(r["ctx"], r["i"]): float(r["ok"]) for r in rows if r["arm"] == arm and cat(r) in a.cats}
    assert set(R) == set(A) and R, (spec, len(R), len(A))
    ctx = {}
    for k in R: ctx.setdefault(k[0], []).append(A[k] - R[k])
    cl = [(sum(v), len(v)) for _, v in sorted(ctx.items())]
    n = sum(c[1] for c in cl); d = sum(c[0] for c in cl) / n
    strata.append(cl)
    print(f"{spec}: n={n} contexts={len(cl)} ref={sum(R.values()) / n:.3f} arm={sum(A.values()) / n:.3f} diff={d:+.3f}")
tot = sum(c[0] for cl in strata for c in cl); n = sum(c[1] for cl in strata for c in cl); est = tot / n
rng = random.Random(a.seed); bs = []
for _ in range(a.B):
    s = m = 0
    for cl in strata:
        for _ in cl:
            c = rng.choice(cl); s += c[0]; m += c[1]
    bs.append(s / m)
bs.sort(); lo, hi = bs[int(0.025 * a.B)], bs[int(0.975 * a.B) - 1]
print(f"POOLED {'+'.join(a.cats)} arm - ref = {est:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  n={n} models={len(strata)}")

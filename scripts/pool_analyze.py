"""Pooled paired comparison across several (file, ref arm, arm) strata (written for PREREGISTRATION H, before its data exist).

Each --pair FILE::REF::ARM is one stratum (e.g. one model x one MAB length). Rows are matched on their question id (upd_run: 'i',
lme_run: 'qid'); the outcome is 'ok' (upd_run) or 'label' (judged lme_run). --subset conflict|static|all filters upd_run rows.
Pooled statistic: mean over all matched questions of (arm - ref); 95% CI from a stratified paired bootstrap (questions resampled
with replacement within each stratum, stratum sizes fixed). Per-stratum differences are printed as well."""
import argparse, json, random

ap = argparse.ArgumentParser()
ap.add_argument("--pair", nargs="+", required=True, help="FILE::REF::ARM")
ap.add_argument("--subset", default="all", choices=["all", "conflict", "static"])
ap.add_argument("--B", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()


def outcome(r): return float(r["label"] if "label" in r else r["ok"])


def keep(r):
    if a.subset == "all": return True
    return r.get("conflict") is (a.subset == "conflict")


strata = []
for spec in a.pair:
    f, ref, arm = spec.split("::")
    rows = json.load(open(f))["rows"]; idk = "qid" if "qid" in rows[0] else "i"
    R = {r[idk]: outcome(r) for r in rows if r["arm"] == ref and keep(r)}
    A = {r[idk]: outcome(r) for r in rows if r["arm"] == arm and keep(r)}
    assert set(R) == set(A) and R, (spec, len(R), len(A))
    d = [A[k] - R[k] for k in sorted(R)]
    strata.append((spec, d, sum(R.values()) / len(R), sum(A.values()) / len(A)))
    print(f"{spec}: n={len(d)} ref={strata[-1][2]:.3f} arm={strata[-1][3]:.3f} diff={sum(d)/len(d):+.3f}")
n = sum(len(d) for _, d, _, _ in strata); est = sum(sum(d) for _, d, _, _ in strata) / n
rng = random.Random(a.seed); bs = []
for _ in range(a.B):
    bs.append(sum(sum(rng.choice(d) for _ in d) for _, d, _, _ in strata) / n)
bs.sort(); lo, hi = bs[int(0.025 * a.B)], bs[int(0.975 * a.B) - 1]
print(f"POOLED [{a.subset}] arm - ref = {est:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  n={n} strata={len(strata)}")

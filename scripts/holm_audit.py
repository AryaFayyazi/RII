"""Multiplicity audit over all preregistered primary tests (docs/audit/primary_tests.csv). One-sided p-values from the reported
95% bootstrap CIs by a normal approximation (SE = (hi - lo) / 3.92; H0: effect <= bar), then Holm's step-down at familywise 0.05.
Families: (a) every primary test in every preregistration (C..V); (b) the method of record U and its mechanism/control tests (I, J, L, M, N, X,
O, Q, V, SB, FP, OK, T1, RV, S, W, X2, NW; V-D is a count criterion (8/8, 8/8) with no single p-value and is not included). Tests reported without a CI (C4) count as failures with p = 1. (c) PREREG B (published baselines) and (d) PREREG P29-C (Llama, dst=all), each its own family of 4 tests, also counted in (a). Approximate: the bootstrap CIs are not exactly normal."""
import csv, math, sys
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "docs/audit/primary_tests.csv")))
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
for r in rows:
    if r["lo"] == "": r["p"] = 1.0; continue
    est, lo, hi, bar = (float(r[k]) for k in ("est", "lo", "hi", "bar"))
    se = max((hi - lo) / 3.92, 1e-9); r["p"] = 1 - Phi((est - bar) / se)


def holm(sub, name):
    s = sorted(sub, key=lambda r: r["p"]); m = len(s); stop = False
    for i, r in enumerate(s):
        thr = 0.05 / (m - i)
        if stop or r["p"] > thr: stop = True; r["holm_" + name] = "no"
        else: r["holm_" + name] = "yes"
    n_reg = sum(r["verdict_as_registered"] == "PASS" for r in sub); n_h = sum(r["holm_" + name] == "yes" for r in sub)
    print(f"family {name}: {m} tests; passed as registered {n_reg}; survive Holm (FWER 0.05) {n_h}")
    lost = [r["prereg"] + " " + r["test"] for r in sub if r["verdict_as_registered"] == "PASS" and r["holm_" + name] == "no"]
    print("  registered PASS but not surviving Holm:", lost or "none")


holm(rows, "all"); holm([r for r in rows if r["prereg"] in "IJLMNOQVXY" or r["prereg"] in ("SB", "FP", "OK", "T1", "RV", "S", "W", "X2", "NW")], "U")
if any(r["prereg"] == "B" for r in rows): holm([r for r in rows if r["prereg"] == "B"], "B")   # PREREG B: own family
if any(r["prereg"] == "P29C" for r in rows): holm([r for r in rows if r["prereg"] == "P29C"], "P29C")   # PREREG P29-C: own family
fields = list(dict.fromkeys(k for r in rows for k in r))
w = csv.DictWriter(open("docs/audit/primary_tests_holm.csv", "w"), fieldnames=fields)
w.writeheader(); [w.writerow({k: r.get(k, "") for k in fields}) for r in rows]

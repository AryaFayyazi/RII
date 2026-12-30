"""Stage DV (docs/rii.md): the five bars for the candidate, written before the data. Usage: dv_analyze.py RESULTS_DIR [PREFIX=DV]"""
import json, sys
import numpy as np
NEW, REF = ["q38", "muse30", "gm4", "oss20"], "q3"; D = sys.argv[1]; PX = sys.argv[2] if len(sys.argv) > 2 else "DV"; U = "g:ci30d4+frz+csk4:80:src:q"; C = "g:ci30d4+nm+frz+csk4:80:all:q"; T = []
load = lambda k, t: json.load(open(f"{D}/{PX}_{k}_{t}.json"))["rows"]
def facts(t, arm):
    """(changed, unchanged + re-mentioned): lists of 0/1 over FC-Fresh dev and FC-synth sdev, keyed by question."""
    ch, un = {}, {}
    for k in ("ff", "sy"):
        for r in load(k, t):
            if r["arm"] == arm: (ch if r["conflict"] and not r.get("rm") else un)[k, r["ctx"], r["i"]] = float(r["ok"])
    return ch, un
R = {}
for t in NEW + [REF]:
    try:
        P = {a: {r["seed"]: r["acc"] for r in load("pi", t) if r["arm"] == a} for a in ("base", U, C)}; F = {a: facts(t, a) for a in ("base", U, C)}; H = load("hot", t)
    except FileNotFoundError as e: print("missing", e.filename); continue
    assert sorted(P["base"]) == sorted(P[C]) == [60, 61, 62, 63, 64] and len(H) == 120, t
    assert F["base"][0].keys() == F[C][0].keys() and F["base"][1].keys() == F[C][1].keys() and (len(F[C][0]), len(F[C][1])) == (278, 208), (t, len(F[C][0]), len(F[C][1]))
    m = lambda d: float(np.mean(list(d.values()))) if d else float("nan"); h = lambda a: float(np.mean([r[a]["ok"] for r in H])) if a in H[0] else float("nan")
    R[t] = {a: (m(P[a]), m(F[a][0]), m(F[a][1]), h(a)) for a in ("base", U, C)}; print(f"{t:7s}", "  ".join(f"{n} {a0:.3f} / {u:.3f} / {c:.3f}" for n, a0, u, c in zip(("PI", "changed", "unchanged+rm", "HotpotQA"), *(R[t][a] for a in ("base", U, C)))), "  (base / U / C)")
    sub = lambda k, rm: [np.mean([r["ok"] for r in load(k, t) if r["arm"] == a and bool(r.get("rm")) == rm and not (r["conflict"] and not rm)]) for a in ("base", C)]; print("        unchanged FC-Fresh %.3f -> %.3f, FC-synth %.3f -> %.3f; re-mentioned %.3f -> %.3f, %.3f -> %.3f" % (*sub("ff", False), *sub("sy", False), *sub("ff", True), *sub("sy", True)))
if len(R) < 5: raise SystemExit("not complete")
d = lambda t, i, a="base": R[t][C][i] - R[t][a][i]; g = [[d(t, i) for t in NEW + [REF]] for i in range(4)]; eps = 1e-9
bars = {"DV1 PI-LLM": np.mean(g[0][:4]) >= .10 - eps and min(g[0]) >= -.05 - eps, "DV2 changed": np.mean(g[1][:4]) >= -.01 - eps and min(g[1]) >= -.05 - eps, "DV3 unchanged": np.mean(g[2]) >= -.02 - eps and min(g[2]) >= -.05 - eps,
        "DV4 HotpotQA": np.mean(g[3]) >= -.02 - eps, "DV5 against U": d(REF, 0, U) >= -.05 - eps and d(REF, 1, U) >= -.03 - eps}
for n, x in zip(("PI", "changed", "unchanged+rm", "HotpotQA"), g): print(f"{n:13s} C - base", np.round(x, 3).tolist(), "mean new four %.3f, all %.3f" % (np.mean(x[:4]), np.mean(x)))
print({k: bool(v) for k, v in bars.items()}, "\nVERDICT:", "all bars hold" if all(bars.values()) else "the repair fails DV")

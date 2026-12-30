"""CPU checks for the third external review (post hoc, docs/rii.md). Usage: review3_checks.py RESULTS_DIR OUT.json
paths    FC-Fresh answers behind Table 1 (reference code) against those behind the rewriting table (fast code): same questions, how many answers and scores differ
profile  MemConflict: written profiles that ended by themselves against those cut at the length limit, with base and RII on the same contexts
even     MemConflict: share of questions about changed facts at which RII breaks even, users resampled"""
import json, sys
import numpy as np
R = sys.argv[1]; out = {}; rng = np.random.default_rng(0); L = lambda f: json.load(open(f"{R}/{f}.json"))
out["paths"] = {}
for t, fs in dict(q7=("I_ff_q7_a", "I_ff_q7_b", "I_ff_q7_c"), q14=("I_ff_q14",), q3=("L_ff_q3",), m7=("I_ff_m7",), l8=("I_ff_l8",)).items():
    rec = []
    for f in fs:
        try: d = L(f)
        except FileNotFoundError: continue
        if d["args"].get("split") == "test3": rec += [r for r in d["rows"] if not r.get("rm")]
    fast = [r for r in L(f"RW_{t}")["rows"] if r["arm"] != "rw"]; o = out["paths"][t] = {}
    for arm in ("fbase", next(r["arm"] for r in fast if r["arm"].startswith("fg"))):
        A = {(r["ctx"], r["i"]): r for r in rec if r["arm"] == ("base" if arm == "fbase" else arm[1:])}; F = {(r["ctx"], r["i"]): r for r in fast if r["arm"] == arm}
        if not A: print(t, arm, "no reference rows"); continue
        assert A.keys() == F.keys() and all(A[k]["gold"] == F[k]["gold"] for k in A), (t, arm, len(A), len(F)); c = [k for k in A if A[k]["conflict"]]; name = "base" if arm == "fbase" else "rii"
        o[name] = dict(n=len(A), text_differs=sum(A[k]["pred"].strip() != F[k]["pred"].strip() for k in A), n_changed=len(c), ref=np.mean([A[k]["ok"] for k in c]), fast=np.mean([F[k]["ok"] for k in c]),
                       only_ref=sum(A[k]["ok"] and not F[k]["ok"] for k in c), only_fast=sum(F[k]["ok"] and not A[k]["ok"] for k in c)); print(t, name, o[name])
P = {t: L(f"MC_{t}") for t in "q7 q14 q3 m7 l8 gm12".split()}; NM = lambda a: "rw" if a == "rw" else "base" if a in ("base", "fbase") else "rii"
print(sorted({r["kind"] for d in P.values() for r in d["rows"]}))
out["profile"] = {}
for t, d in P.items():
    cutc = {c["ctx"]: c["rw_cut"] for c in d["ctx"] if c["arm"] == "rw"}; o = out["profile"][t] = dict(cut=sum(cutc.values()), n=len(cutc))
    for w in (False, True):
        for kind in ("changed", "stable"):
            for arm in ("base", "rii", "rw"):
                x = [r["ok"] for r in d["rows"] if NM(r["arm"]) == arm and cutc[r["ctx"]] == w and (r["kind"] == "changed") == (kind == "changed")]
                o[f"{'cut' if w else 'finished'}/{kind}/{arm}"] = [len(x), float(np.mean(x)) if x else None]
    print(t, o)
U = sorted({r["user"] for r in P["q7"]["rows"]})
def g(kind): return np.array([[sum((1 if NM(r["arm"]) == "rii" else -1) * r["ok"] for r in d["rows"] if r["user"] == u and NM(r["arm"]) != "rw" and (r["kind"] == "changed") == kind) for u in U] for d in P.values()], float)
def n(kind): return np.array([sum(r["user"] == u and NM(r["arm"]) == "rii" and (r["kind"] == "changed") == kind for r in P["q7"]["rows"]) for u in U], float)
G, S, ng, ns = g(True), g(False), n(True), n(False); one = np.ones((1, len(U))); W = np.stack([np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U)) for _ in range(10000)]).astype(float)
def even(W): a = (W @ G.mean(0)) / (W @ ng); b = (W @ S.mean(0)) / (W @ ns); return a, b, -b / (a - b)
a, b, p = even(one); bs = even(W)[2]; out["even"] = dict(changed=a[0], stable=b[0], n_changed=ng.sum(), n_stable=ns.sum(), share=p[0], ci=np.percentile(bs, [2.5, 97.5]).tolist(), actual=ng.sum() / (ng.sum() + ns.sum())); print(out["even"])
# pooled over the profiles that ended by themselves (each model with any)
fin = {k: [np.mean([r["ok"] for t, d in P.items() for r in d["rows"] if NM(r["arm"]) == arm and (r["kind"] == "changed") == (k == "changed") and not {c["ctx"]: c["rw_cut"] for c in d["ctx"] if c["arm"] == "rw"}[r["ctx"]]]) for arm in ("base", "rii", "rw")] for k in ("changed", "stable")}
out["finished_pooled"] = {k: [float(x) for x in v] for k, v in fin.items()}; print("finished only, pooled (base, rii, profile)", fin)
json.dump(out, open(sys.argv[2], "w"), indent=1, default=float)

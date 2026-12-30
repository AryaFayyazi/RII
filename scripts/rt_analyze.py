"""PREREGISTRATION RT: fresh test of the frozen gate on the models that pass RM. Written before any RM data. Usage: rt_analyze.py RESULTS_DIR [--json OUT] [TAG ...]"""
import json, os, sys
from collections import defaultdict
import numpy as np
A = sys.argv[1:]; OUT = A.pop(A.index("--json") + 1) if "--json" in A else None; A = [x for x in A if x != "--json"]; D, TAGS = A[0], A[1:] or ["q38", "gm4", "oss20"]; B = 10000
has = lambda n: os.path.exists(f"{D}/{n}.json"); rows = lambda n: json.load(open(f"{D}/{n}.json"))["rows"]


def comp(a, b, cl):
    """{item: score} of base and RII -> means, paired difference, 95% interval (clusters cl(item) resampled)."""
    assert a and a.keys() == b.keys(), (len(a), len(b)); g = defaultdict(list); [g[cl(k)].append(float(b[k]) - float(a[k])) for k in sorted(a)]
    s = np.array([sum(v) for v in g.values()]); n = np.array([len(v) for v in g.values()]); i = np.random.default_rng(0).integers(0, len(s), (B, len(s)))
    return [float(np.mean([float(v) for v in x.values()])) for x in (a, b)] + [float(s.sum() / n.sum()), *map(float, np.quantile(s[i].sum(1) / n[i].sum(1), [.025, .975]))]


def cut(r): return len(r["pred"].split()) >= 10 and not r["ok"]
out = {}
for t in TAGS:
    if not all(has(f"RT_{p}_{t}") for p in ("ff", "pi", "hot")): print(t, "not finished or not run"); continue
    F, P, H = rows(f"RT_ff_{t}"), rows(f"RT_pi_{t}"), rows(f"RT_hot_{t}"); C = next(r["arm"] for r in P if r["arm"] != "base"); assert "+at+nm+" in C
    fc = lambda x, ch: {(r["ctx"], r["i"]): r["ok"] for r in F if r["arm"] == x and (r["conflict"] and not r.get("rm")) == ch}; pi = lambda R, x: {r["seed"]: r["acc"] for r in R if r["arm"] == x}
    assert (len(fc("base", True)), len(fc("base", False)), len(pi(P, "base")), len(H)) == (1106, 397, 20, 1000), t
    o = dict(arm=C, pi=comp(pi(P, "base"), pi(P, C), lambda k: k), changed=comp(fc("base", True), fc(C, True), lambda k: k[0]), unchanged=comp(fc("base", False), fc(C, False), lambda k: k[0]),
             hotpot=comp({r["id"]: r["base"]["ok"] for r in H}, {r["id"]: r[C]["ok"] for r in H}, lambda k: k), cut={x: sum(cut(r) for r in F if r["arm"] == x) for x in ("base", C)})
    if has(f"RT_pistd_{t}"): Q = rows(f"RT_pistd_{t}"); o["pi_standard"] = comp(pi(Q, "base"), pi(Q, C), lambda k: k)
    ok = {b: o[k][3] > x for b, k, x in (("RT1", "pi", 0), ("RT2", "changed", -.05), ("RT3", "unchanged", -.05), ("RT4", "hotpot", -.05))}; o["bars"] = ok; out[t] = o
    print(t, C, "cut-off replies", o["cut"]); [print(f"    {k:12s} {o[k][0]:.3f} -> {o[k][1]:.3f}  {o[k][2]:+.3f} [{o[k][3]:+.3f}, {o[k][4]:+.3f}]") for k in ("pi", "pi_standard", "changed", "unchanged", "hotpot") if k in o]
    print("   ", ok, "RT", "PASSED" if all(ok.values()) else "FAILED")
if OUT: json.dump(out, open(OUT, "w"), indent=1)

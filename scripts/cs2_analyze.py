"""Round CS, stage CS2: the bars of DV for the gate at+nm with the number of heads chosen on K-Cal. Written before the data.
Usage: cs2_analyze.py RESULTS_DIR            verdict over the five models
       cs2_analyze.py RESULTS_DIR --guard    exit code 1 if q38 is missing or any finished model already breaks a "no model below -0.05" bar (later models are then not run)"""
import json, os, sys
import numpy as np
NEW, REF = ["q38", "muse30", "gm4", "oss20"], "q3"; D = sys.argv[1]; GUARD = "--guard" in sys.argv; U = "g:ci30d4+frz+csk4:80:src:q"; eps = 1e-9
J = lambda n: json.load(open(f"{D}/CS2_{n}.json"))
def model(t):
    """None if unfinished; dict(K, d = C - base for PI, changed, unchanged + re-mentioned, HotpotQA; u = C - U for PI, changed, if U was run)."""
    if not os.path.exists(f"{D}/CS2_pick_{t}.json"): return None
    K = J(f"pick_{t}")["result"]["0.05"]["K"]
    if K == 0: return dict(K=0, d=[0.0] * 4, u=None, a=None)
    if not os.path.exists(f"{D}/CS2_hot_{t}.json"): return None
    P, F, S, H = J(f"pi_{t}")["rows"], J(f"ff_{t}")["rows"], J(f"sy_{t}")["rows"], J(f"hot_{t}")["rows"]; C = next(r["arm"] for r in P if "+at+" in r["arm"]); arms = ["base", C] + ([U] if any(r["arm"] == U for r in P) else []); A = {}
    for x in arms:
        pi = {r["seed"]: r["acc"] for r in P if r["arm"] == x}; assert sorted(pi) == [60, 61, 62, 63, 64], (t, x); f = [r for r in F + S if r["arm"] == x]
        ch = [r["ok"] for r in f if r["conflict"] and not r.get("rm")]; un = [r["ok"] for r in f if not r["conflict"] or r.get("rm")]; assert (len(ch), len(un)) == (278, 208) and len(H) == 120, (t, x, len(ch), len(un), len(H))
        A[x] = [float(np.mean(list(pi.values()))), float(np.mean(ch)), float(np.mean(un)), float(np.mean([r[x]["ok"] for r in H]))]
    return dict(K=K, a=A, d=[A[C][i] - A["base"][i] for i in range(4)], u=[A[C][i] - A[U][i] for i in range(2)] if U in A else None)
R = {t: model(t) for t in NEW + [REF]}; below = lambda r: min(r["d"][:3]) < -.05 - eps
for t, r in R.items(): print(f"{t:7s}", "not finished" if r is None else f"K {r['K']:5d}  C - base: PI {r['d'][0]:+.3f}  changed {r['d'][1]:+.3f}  unchanged+rm {r['d'][2]:+.3f}  HotpotQA {r['d'][3]:+.3f}" + (f"  | C - U: PI {r['u'][0]:+.3f} changed {r['u'][1]:+.3f}" if r["u"] else "") + ("  BREAKS A BAR" if below(r) else ""))
    
if r_abs := {t: r["a"] for t, r in R.items() if r and r["a"]}: [print("   ", t, x[:34], np.round(v, 3).tolist()) for t, A in r_abs.items() for x, v in A.items()]
if GUARD:
    ok = R["q38"] is not None and R["q38"]["K"] > 0 and not any(r is not None and below(r) for r in R.values()); print("GUARD:", "go on" if ok else "stop"); sys.exit(0 if ok else 1)
if any(r is None for r in R.values()): raise SystemExit("not complete")
g = [[R[t]["d"][i] for t in NEW + [REF]] for i in range(4)]; u = R[REF]["u"]
bars = {"DV1 PI-LLM": np.mean(g[0][:4]) >= .10 - eps and min(g[0]) >= -.05 - eps, "DV2 changed": np.mean(g[1][:4]) >= -.01 - eps and min(g[1]) >= -.05 - eps, "DV3 unchanged": np.mean(g[2]) >= -.02 - eps and min(g[2]) >= -.05 - eps,
        "DV4 HotpotQA": np.mean(g[3]) >= -.02 - eps, "DV5 against U": u is not None and u[0] >= -.05 - eps and u[1] >= -.03 - eps}
print({k: bool(v) for k, v in bars.items()}, "\nVERDICT:", "all bars hold" if all(bars.values()) else "the repair fails")

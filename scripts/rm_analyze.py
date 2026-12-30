"""PREREGISTRATION RM: per-model bars for the frozen gate on finished answers. Written before the data. Usage: rm_analyze.py RESULTS_DIR [TAG ...]"""
import json, os, sys
import numpy as np
D, TAGS = sys.argv[1], sys.argv[2:] or ["q38", "gm4", "oss20"]; eps = 1e-9
J = lambda n: json.load(open(f"{D}/{n}.json"))
cut = lambda r: len(r["pred"].split()) >= 10 and not r["ok"]                       # a reply that was still explaining when it was cut
for t in TAGS:
    pick = next((p for p in (f"RM_pick_{t}", f"CS2_pick_{t}") if os.path.exists(f"{D}/{p}.json")), None)
    if pick is None: print(t, "not finished"); continue
    K = J(pick)["result"]["0.05"]["K"]
    if K == 0: print(t, "K 0: RII off, RM FAILS"); continue
    hot = next((h for h in (f"RM_hot_{t}", f"CS2_hot_{t}") if os.path.exists(f"{D}/{h}.json")), None)
    if hot is None or not all(os.path.exists(f"{D}/RM_{p}_{t}.json") for p in ("pi", "ff", "sy")): print(t, "not finished"); continue
    P, F, S, H = J(f"RM_pi_{t}")["rows"], J(f"RM_ff_{t}")["rows"], J(f"RM_sy_{t}")["rows"], J(hot)["rows"]
    C = next(r["arm"] for r in P if r["arm"] != "base"); assert "+at+nm+" in C; A, X = {}, {}
    for x in ("base", C):
        pi = {r["seed"]: r["acc"] for r in P if r["arm"] == x}; assert sorted(pi) == list(range(65, 75)), (t, x, sorted(pi)); f = [r for r in F + S if r["arm"] == x]
        ch = [r for r in f if r["conflict"] and not r.get("rm")]; un = [r for r in f if not r["conflict"] or r.get("rm")]; assert len(H) == 120 and len({r["ctx"] for r in F}) == 4 and len({r["ctx"] for r in S}) == 2
        m = lambda q: float(np.mean([r["ok"] for r in q])); A[x] = [float(np.mean(list(pi.values()))), m(ch), m(un), float(np.mean([r[x]["ok"] for r in H]))]
        X[x] = dict(pi=[round(pi[s], 3) for s in sorted(pi)], n=(len(ch), len(un)), cut=sum(map(cut, f)), old=sum(r["old"] for r in ch))
    d = [A[C][i] - A["base"][i] for i in range(4)]; ok = [d[0] >= .10 - eps] + [v >= -.05 - eps for v in d[1:]]
    print(f"{t}  heads {K}"); [print("   ", x[:40], np.round(A[x], 3).tolist(), X[x]) for x in A]
    print("    difference", " ".join(f"{n} {v:+.3f} {'ok' if o else 'MISSED'}" for n, v, o in zip(("PI-LLM", "changed", "unchanged+rm", "HotpotQA"), d, ok)), "| RM", "PASSED" if all(ok) else "FAILED")

"""Where does inhibition act: while the model reads the context (co), while it answers (ao), or both (RII of record)? Stored arms of PREREG R (seeds 400-409, FC-Fresh test3).
Usage: where_analyze.py RESULTS_DIR OUT.json. Paired differences to base and to RII, contexts or streams resampled (10,000 draws)."""
import json, sys
import numpy as np
R = sys.argv[1]; out = {}; rng = np.random.default_rng(0)
def boot(d):      # d: list of per-cluster arrays of paired differences
    s = np.array([x.sum() for x in d], float); n = np.array([len(x) for x in d], float); i = rng.integers(0, len(d), (10000, len(d))); b = s[i].sum(1) / n[i].sum(1); return [s.sum() / n.sum(), *np.percentile(b, [2.5, 97.5])]
for t, sk in (("q7", "+csk4"), ("l8", "")):
    arms = dict(base="base", rii=f"g:ci30d4+frz{sk}:80:src:q", read=f"g:ci30d4+frz{sk}+co:80:src:q", answer=f"g:ci30d4+frz{sk}+ao:80:src:q")
    p = {(r["arm"], r["seed"]): r["acc"] for r in json.load(open(f"{R}/R_pi_{t}.json"))["rows"]}; f = {(r["arm"], r["ctx"], r["i"]): r for r in json.load(open(f"{R}/R_ff_{t}.json"))["rows"]}
    T = {"PI-LLM": {a: {s: np.array([p[v, s]]) for v_, s in p if v_ == "base"} for a, v in arms.items()}}
    for k, w in (("changed", lambda r: r["conflict"] and not r["rm"]), ("unchanged", lambda r: not r["conflict"] and not r["rm"]), ("re-mentioned", lambda r: r["rm"])):
        ks = [(c, i) for a, c, i in f if a == "base" and w(f[a, c, i])]; T[k] = {a: {c: np.array([f[v, c, i]["ok"] for cc, i in ks if cc == c], float) for c in sorted({c for c, _ in ks})} for a, v in arms.items()}
    for k, d in T.items():
        for a in arms:
            o = out[f"{t}/{k}/{a}"] = dict(acc=float(np.concatenate(list(d[a].values())).mean()), n=sum(map(len, d[a].values())), vs_base=boot([d[a][c] - d["base"][c] for c in d[a]]), vs_rii=boot([d[a][c] - d["rii"][c] for c in d[a]]))
            print(f"{t} {k:13s} {a:7s} {o['acc']:.3f} n={o['n']}  vs base {o['vs_base'][0]:+.3f} [{o['vs_base'][1]:+.3f}, {o['vs_base'][2]:+.3f}]  vs RII {o['vs_rii'][0]:+.3f} [{o['vs_rii'][1]:+.3f}, {o['vs_rii'][2]:+.3f}]")
json.dump(out, open(sys.argv[2], "w"), indent=1)

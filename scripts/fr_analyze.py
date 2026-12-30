"""PREREGISTRATION FR (docs/rii.md): the final run of the frozen method. One row per finished model: base, RII, paired difference with its 95% interval (percentile bootstrap, B = 10,000, seed 0;
contexts, streams or questions resampled), the method of record on the same items where the paper has it, the repeat of the base answers, then the bars and the pooled means.
Usage: fr_analyze.py RESULTS_DIR [--json OUT] [--partial]"""
import json, os, sys
from collections import defaultdict
import numpy as np
R = sys.argv[1]; B = 10000; OLD = ("g:ci30d4+frz+csk4:80:src:q", "g:ci30d4+frz:80:src:q")
BASE = {  # files with the base answers of the paper: FC-Fresh, PI-LLM, HotpotQA
    "q7": ("I_ff_q7_a I_ff_q7_b I_ff_q7_c", "I_pi_q7_a I_pi_q7_b", "I_hot_q7_0 I_hot_q7_1"), "q14": ("I_ff_q14", "I_pi_q14", "T1_hot_q14"), "q72": ("Y_ff_q72", "Y_pi_q72", "Y_hot_q72"), "q3": ("L_ff_q3", "L_pi_q3fix", "L_hot_q3fix"),
    "q30": ("N_ff_q30", "N_pi_q30", "N_hot_q30"), "m7": ("I_ff_m7", "I_pi_m7", "T1_hot_m7"), "l8": ("I_ff_l8", "I_pi_l8", "T1_hot_l8"), "l70": ("X_ff_l70", "X_pi_l70", "X_hot_l70"), "gm12": ("M_ff_gm12", "M_pi_gm12", "M_hot_gm12_0 M_hot_gm12_1"),
    "gm27": ("N_ff_gm27", "T1_pi_gm27", "T1_hot_gm27")}
NEW = ["q38", "gm4", "muse30", "oss20"]; has = lambda f: os.path.exists(f"{R}/{f}.json"); load = lambda fs: [r for f in fs.split() for r in json.load(open(f"{R}/{f}.json"))["rows"]]


def boot(g):
    s = np.array([sum(c) for c in g], float); n = np.array([len(c) for c in g], float); i = np.random.default_rng(0).integers(0, len(s), (B, len(s)))
    return [float(s.sum() / n.sum()), *map(float, np.quantile(s[i].sum(1) / n[i].sum(1), [.025, .975]))]


def comp(a, b, cl):
    """a, b: {item: score} -> mean a, mean b, b - a with interval; clusters cl(item)."""
    assert a.keys() == b.keys() and a, ("items differ", len(a), len(b)); g = defaultdict(list); [g[cl(k)].append(float(b[k]) - float(a[k])) for k in sorted(a)]
    return [float(np.mean([float(v) for v in x.values()])) for x in (a, b)] + boot(list(g.values()))


def arms(t, part):
    """{'base', 'new', 'old'} -> {item: (score, kind)} for part 0 FC-Fresh, 1 PI-LLM, 2 HotpotQA."""
    f = ("FR_ff_", "FR_pi_", "FR_hot_")[part] + t; rows = load(f); ref = rows if t in NEW else load(BASE[t][part])
    if part == 2:
        k = next(x for x in rows[0] if "+at+" in x); get = lambda rs, a: {r["id"]: r[a]["ok"] for r in rs}; o = next((x for x in ref[0] if x in OLD), None); return dict(base=get(ref, "base"), new=get(rows, k), old=o and get(ref, o))
    k = next(r["arm"] for r in rows if "+at+" in r["arm"]); o = next((r["arm"] for r in ref if r["arm"] in OLD), None)
    if part == 1: get = lambda rs, a: {r["seed"]: r["acc"] for r in rs if r["arm"] == a}
    else: get = lambda rs, a: {(r["ctx"], r["i"], "c" if r["conflict"] and not r.get("rm") else "u"): r["ok"] for r in rs if r["arm"] == a}
    return dict(base=get(ref, "base"), new=get(rows, k), old=o and get(ref, o))


out, miss = {}, []
for t in list(BASE) + NEW:
    P = next((json.load(open(f"{R}/{p}_pick_{t}.json"))["result"]["0.05"]["K"] for p in ("CS2", "FR") if has(f"{p}_pick_{t}")), None); o = {"K": P}
    if P == 0: out[t] = o; continue                       # RII off: answers equal base by construction
    if P is None or not all(has(x + t) for x in ("FR_ff_", "FR_pi_", "FR_hot_")): miss.append(t); continue
    F, I, H = (arms(t, p) for p in range(3)); n = {x: sum(k[2] == x for k in F["base"]) for x in "cu"}; assert n == (dict(c=1106, u=397) if t in NEW else dict(c=711, u=236)), (t, n)
    assert len(H["base"]) == 1000 and len(I["base"]) in (10, 20), (t, len(H["base"]), len(I["base"])); sub = lambda d, x: {k: v for k, v in d.items() if k[2] == x}
    for nm, d, cl in (("changed", {a: v and sub(v, "c") for a, v in F.items()}, lambda k: k[0]), ("unchanged", {a: v and sub(v, "u") for a, v in F.items()}, lambda k: k[0]), ("pi", I, lambda k: k), ("hotpot", H, lambda k: k)):
        o[nm] = comp(d["base"], d["new"], cl)
        if d["old"]: o[nm + "_vs_old"] = comp(d["old"], d["new"], cl)
    if t in BASE:                                         # today's code against the base answers of the paper
        p, q = load(f"FR_par_ff_{t}"), {(r["ctx"], r["i"]): r["pred"] for r in load(BASE[t][0]) if r["arm"] == "base"}; e = np.mean([r["pred"] == q[r["ctx"], r["i"]] for r in p]); s = load(f"FR_par_pi_{t}")[0]
        o["repeat"] = [float(e), float(s["acc"]), float(I["base"][s["seed"]])]
    out[t] = o
w = lambda v: f"{v[0]:.3f} -> {v[1]:.3f} {v[2]:+.3f} [{v[3]:+.3f},{v[4]:+.3f}]"
for t, o in out.items():
    print(f"{t:7s} K {o['K']}", "RII off" if o["K"] == 0 else "| " + " | ".join(f"{k} {w(o[k])}" for k in ("changed", "unchanged", "pi", "hotpot")))
    if "pi_vs_old" in o: print("        new - method of record:", " | ".join(f"{k} {o[k + '_vs_old'][2]:+.3f} [{o[k + '_vs_old'][3]:+.3f},{o[k + '_vs_old'][4]:+.3f}]" for k in ("changed", "unchanged", "pi", "hotpot")), "| base repeated: same answers %.3f, PI %.3f (paper %.3f)" % tuple(o["repeat"]))
if miss: print("not finished:", miss)
low = dict(FR1=("changed", 0), FR2=("pi", 0), FR3=("unchanged", -.05), FR4=("hotpot", -.05))
for b, (k, x) in low.items():                           # RII off counts as no gain and no harm
    ok = [t for t, o in out.items() if (o[k][3] if o["K"] else 0.) > x]; print(f"{b} {k}: lower bound > {x} on {len(ok)} of {len(BASE) + len(NEW)}", "not on", [t for t in list(BASE) + NEW if t not in ok], "| mean over models", round(float(np.mean([o[k][2] if o["K"] else 0 for o in out.values()])), 3) if out else "")
if "--json" in sys.argv: json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)

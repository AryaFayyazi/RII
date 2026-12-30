"""Results of the newest models (PREREGISTRATIONS S, NW, PF, X2) for every table and figure of the paper, from the raw files. Writes docs/figs/newmodels.json and
prints one line per model. A part without a result file is left out and listed as missing: nothing is filled in. Bootstraps as in fig_cis.py and make_extra_tables.py
(percentile, B = 10,000, seed 0; contexts, streams, questions or source traces resampled).
Usage: python scripts/newmodels.py RESULTS_DIR TAG[:pf] ...      TAG:pf = PI-LLM with the started reply (amendment NW-A1, PREREG PF)"""
import json, os, re, sys
from collections import defaultdict
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from std.pidata import stream
R = sys.argv[1]; U, B = "g:ci30d4+frz+csk4:80:src:q", 10000
NAME = dict(oss20="gpt-oss-20b", muse30="Muse-Glimmer-30B", q38="Qwen3.8-27B", gm4="Gemma-4-31B", gm12="Gemma-3-12B")
PRE = dict(oss20="S", muse30="S", q38="NW", gm4="NW", gm12="none")   # gm12: only its FC-Para (X2 addition) and StateBench (PREREG SB) rows are read here
PAT = r"[Tt]he current value of (.+?) is (.+?)(?:\.\s|\.$|\n|$)"                      # identical to std/pidata.score and answer_positions.py
has = lambda f: os.path.exists(f"{R}/{f}.json")
load = lambda f: json.load(open(f"{R}/{f}.json"))["rows"]


def boot(clusters):
    s = np.array([sum(c) for c in clusters], float); n = np.array([len(c) for c in clusters], float); i = np.random.default_rng(0).integers(0, len(s), (B, len(s)))
    return [float(s.sum() / n.sum()), *map(float, np.quantile(s[i].sum(1) / n[i].sum(1), [.025, .975]))]


def paired(rows, key, cl, ok, b="base"):
    """rows with one arm each -> base accuracy, RII accuracy, paired difference with its interval."""
    X = {a: {key(r): r for r in rows if r["arm"] == a} for a in (b, U)}; assert X[b].keys() == X[U].keys() and X[b], "arms differ in items"
    g = defaultdict(list); [g[cl(X[b][k])].append(float(ok(X[U][k])) - float(ok(X[b][k]))) for k in X[b]]
    return [float(np.mean([ok(r) for r in X[a].values()])) for a in (b, U)] + boot(list(g.values()))


def wide(rows, cl, ok):
    """rows with both arms inside."""
    g = defaultdict(list); [g[cl(r)].append(float(ok(r[U])) - float(ok(r["base"]))) for r in rows]
    return [float(np.mean([ok(r[a]) for r in rows])) for a in ("base", U)] + boot(list(g.values()))


def kboot(g):
    """FC intervals exactly as the registered scripts/k_analyze.py: contexts in sorted order, random.Random(0), B = 10,000, rank-based percentiles."""
    import random
    cl = [(sum(v), len(v)) for _, v in sorted(g.items())]; rng = random.Random(0); bs = []
    for _ in range(B):
        s = m = 0
        for _ in cl:
            c = rng.choice(cl); s += c[0]; m += c[1]
        bs.append(s / m)
    bs.sort(); return [sum(c[0] for c in cl) / sum(c[1] for c in cl), bs[int(.025 * B)], bs[int(.975 * B) - 1]]


def sbwide(rows):
    """StateBench intervals exactly as the registered scripts/sb_analyze.py: traces (source_example_id) in order of first appearance, random.Random(0), B = 10,000, rank-based percentiles."""
    import random
    g = defaultdict(lambda: [0.0, 0])
    for r in rows: c = g[r["source_example_id"]]; c[0] += float(r[U]["ok"]) - float(r["base"]["ok"]); c[1] += 1
    cl = list(g.values()); rng = random.Random(0); bs = []
    for _ in range(B):
        s = m = 0
        for _ in cl:
            c = rng.choice(cl); s += c[0]; m += c[1]
        bs.append(s / m)
    bs.sort(); n = sum(c[1] for c in cl)
    return [float(np.mean([r[a]["ok"] for r in rows])) for a in ("base", U)] + [sum(c[0] for c in cl) / n, bs[int(.025 * B)], bs[int(.975 * B) - 1]]


def kpaired(rows, it, ok):
    X = {a: {it(r): r for r in rows if r["arm"] == a} for a in ("base", U)}; assert X["base"].keys() == X[U].keys() and X["base"]
    g = defaultdict(list); [g[k[0]].append(float(ok(X[U][k])) - float(ok(X["base"][k]))) for k in X["base"]]
    return [float(np.mean([ok(r) for r in X[a].values()])) for a in ("base", U)] + kboot(g)


def fc(f, o, pre):
    rows = load(f); it = lambda r: (r["ctx"], r["i"])
    for k, n, c in (("changed", 711, lambda r: r["conflict"] and not r.get("rm")), ("unchanged", 189, lambda r: not r["conflict"] and not r.get("rm")), ("rementioned", 47, lambda r: r.get("rm"))):
        q = [r for r in rows if c(r)]; assert len(q) == 2 * n, (f, k, len(q)); o[pre + k] = kpaired(q, it, lambda r: r["ok"])
        if k == "changed": o[pre + "outdated"] = kpaired(q, it, lambda r: r["old"])


def positions(rows):
    out = {}
    for name, arm in (("base", "base"), ("rii", U)):
        h = [0] * 24; none = other = n = 0; S = [r for r in rows if r["arm"] == arm]
        for r in S:
            s = stream(46, 24, r["seed"]); rep = {k.strip().strip("'\"").lower(): v.strip().strip("'\"").rstrip(".").lower() for k, v in re.findall(PAT, r["ans"])}
            for k in s["keys"]:
                n += 1; v = rep.get(k.lower()); H = [x.lower() for x in s["hist"][k]]
                if v is None: none += 1
                elif v in H: h[H.index(v)] += 1
                else: other += 1
        assert abs(h[-1] / n - np.mean([r["acc"] for r in S])) < 1e-6, "parser and logged accuracy differ"
        out[name] = {"streams": len(S), "upd": [x / n for x in h], "other": other / n, "none": none / n}
    return out


res = {}
for spec in sys.argv[2:]:
    t, _, form = spec.partition(":"); o = res[t] = dict(name=NAME[t], pi_form="started reply" if form else "standard"); miss = []
    if has(f"{PRE[t]}_ff_{t}"): fc(f"{PRE[t]}_ff_{t}", o, "")
    else: miss.append("FC-Fresh")
    f = (("PF_pi_" if PRE[t] == "S" else "NW_pf_") if form else f"{PRE[t]}_pi_") + t
    if has(f): rows = load(f); assert len(rows) == 20; o["pi"] = paired(rows, lambda r: r["seed"], lambda r: r["seed"], lambda r: r["acc"]); o["pos"] = positions(rows)
    else: miss.append("PI-LLM")
    if has(f"{PRE[t]}_hot_{t}"): rows = load(f"{PRE[t]}_hot_{t}"); assert len(rows) == 1000; o["hot"] = wide(rows, lambda r: r["id"], lambda x: x["ok"])
    else: miss.append("HotpotQA")
    if has(f"FP_{t}") and len(load(f"FP_{t}")) == 2 * 947: fc(f"FP_{t}", o, "para_")       # a file still being written (fewer rows) is not read
    else: miss.append("FC-Para")
    if has(f"SB_{t}") and len(load(f"SB_{t}")) == 864:                                         # likewise
        rows = load(f"SB_{t}")
        for k, c in (("sb", "aperiodic"), ("sb_control", "r-trivial")): o[k] = sbwide([r for r in rows if r["complexity"] == c])
    else: miss.append("StateBench")
    if has(f"Q_{t}"):
        rows = load(f"Q_{t}"); assert len(rows) == 128; o["Q"] = {}; o["Q_pts"] = [[r["base"]["stale"], r["base"]["latest"], r["U"]["stale"], r["U"]["latest"]] for r in rows]
        for a in ("base", "U", "OT", "OA"):
            g = defaultdict(list); [g[r["seed"]].append(float(r[a]["top1_latest"])) for r in rows if not r["ambiguous"]]; o["Q"][a] = boot(list(g.values()))
    else: miss.append("probe")
    o["missing"] = miss; f3 = lambda v: f"{v[0]:.3f}->{v[1]:.3f} {v[2]:+.3f} [{v[3]:+.3f}, {v[4]:+.3f}]"
    print(f"{NAME[t]} ({o['pi_form']}): " + " | ".join(f"{k} {f3(o[k])}" for k in ("changed", "unchanged", "rementioned", "pi", "hot", "para_changed", "para_outdated", "sb", "sb_control") if k in o))
    if "Q" in o: print("   probe top-1 latest:", {a: round(v[0], 3) for a, v in o["Q"].items()}, "| mean stale/latest attention base", [round(float(np.mean([p[i] for p in o["Q_pts"]])), 3) for i in (0, 1)], "RII", [round(float(np.mean([p[i] for p in o["Q_pts"]])), 3) for i in (2, 3)])
    if miss: print("   missing:", ", ".join(miss))
json.dump(res, open(os.path.join(ROOT, "docs", "figs", "newmodels.json"), "w"), indent=1)

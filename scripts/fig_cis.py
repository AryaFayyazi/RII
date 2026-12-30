"""Per-bar 95% CIs for the paper's bar figures, recomputed from the raw result files (descriptive; the preregistered tests are the
paired differences reported in docs/rii.md). Clustering follows each preregistration: FC by context, PI by stream (seed), mechanism Q by
seed within model. Percentile bootstrap, B = 10,000, seed 0. Every mean is asserted against the value logged in docs/rii.md (as
hard-coded in scripts/make_figs.py), so a figure cannot drift from the log.
Usage: python scripts/fig_cis.py RESULTS_DIR   (writes docs/figs/fig_cis.json)"""
import json, os, random, sys
from collections import defaultdict

R = sys.argv[1]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figs", "fig_cis.json")
B = 10000


def boot(clusters):
    """clusters: list of lists of 0/1 or floats. Returns mean over items and percentile CI from resampling clusters."""
    rng = random.Random(0)
    sums = [(sum(c), len(c)) for c in clusters]
    tot = sum(s for s, _ in sums) / sum(n for _, n in sums)
    k = len(sums); bs = []
    for _ in range(B):
        s = n = 0
        for _ in range(k):
            a, b = sums[rng.randrange(k)]; s += a; n += b
        bs.append(s / n)
    bs.sort()
    return tot, bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


out = {"B": {}, "Q": {}}
# PREREG B: base, DoLa*, H2O*, U per model (arm names as run; settings chosen on dev by b_select.py)
UARM = {"q7": "g:ci30d4+frz+csk4:80:src:q", "m7": "g:ci30d4+frz+csk4:80:src:q", "l8": "g:ci30d4+frz:80:src:q"}
for m in ("q7", "m7", "l8"):
    ff = json.load(open(os.path.join(R, f"B_ff_{m}.json")))["rows"]
    pi = json.load(open(os.path.join(R, f"B_pi_{m}.json")))["rows"]
    arms = sorted({r["arm"] for r in ff})
    order = ["base", next(a for a in arms if a.startswith("dola")), next(a for a in arms if a.startswith("h2o")), UARM[m]]
    out["B"][m] = {}
    for a in order:
        by = defaultdict(list)
        for r in ff:
            if r["arm"] == a and r["conflict"]: by[r["ctx"]].append(1.0 if r["ok"] else 0.0)
        fc = boot(list(by.values()))
        assert sum(len(v) for v in by.values()) == 711, (m, a)
        p = boot([[r["acc"]] for r in pi if r["arm"] == a])
        assert sum(1 for r in pi if r["arm"] == a) == 20
        out["B"][m][a.split(":")[0] if not a.startswith("g:") else "U"] = {"fc": fc, "pi": p}
# PREREG Q: top-1 = latest value at the readout, per model and arm
for m in ("q7", "q14", "q3", "gm12", "l8", "m7"):
    rows = json.load(open(os.path.join(R, f"Q_{m}.json")))["rows"]
    out["Q"][m] = {}
    for a in ("base", "U", "OT", "OA"):
        by = defaultdict(list)
        for r in rows:
            if not r["ambiguous"]: by[r["seed"]].append(1.0 if r[a]["top1_latest"] else 0.0)   # ambiguous keys excluded (prereg Q)
        out["Q"][m][a] = boot(list(by.values()))

# Cross-check against the values plotted (copied from docs/rii.md RESULTS B and Q)
LOG_B_FC = {"q7": (0.350, 0.352, 0.347, 0.588), "m7": (0.208, 0.205, 0.118, 0.692), "l8": (0.481, 0.502, 0.437, 0.792)}
LOG_B_PI = {"q7": (0.000, 0.015, 0.000, 0.621), "m7": (0.000, 0.000, 0.014, 0.118), "l8": (0.020, 0.017, 0.021, 0.067)}
for m in LOG_B_FC:
    got_fc = [out["B"][m][k]["fc"][0] for k in ("base", "dola", "h2o", "U")]
    got_pi = [out["B"][m][k]["pi"][0] for k in ("base", "dola", "h2o", "U")]
    for g, w in zip(got_fc + got_pi, LOG_B_FC[m] + LOG_B_PI[m]):
        assert abs(g - w) < 0.0011, (m, got_fc, got_pi)
# ---- per-unit points for the figures (same raw files)
out["B_pts"] = {}
for m in ("q7", "m7", "l8"):
    ff = json.load(open(os.path.join(R, f"B_ff_{m}.json")))["rows"]; pi = json.load(open(os.path.join(R, f"B_pi_{m}.json")))["rows"]
    out["B_pts"][m] = {}
    for a in sorted({r["arm"] for r in ff}):
        k = "U" if a.startswith("g:") else a.split(":")[0]
        by = defaultdict(list)
        for r in ff:
            if r["arm"] == a and r["conflict"]: by[r["ctx"]].append(1.0 if r["ok"] else 0.0)
        out["B_pts"][m][k] = {"fc": [sum(v) / len(v) for _, v in sorted(by.items())], "pi": [r["acc"] for r in pi if r["arm"] == a]}
# PREREG O dose-response: per-stream strict accuracy per level (RESULTS O means asserted)
rows = json.load(open(os.path.join(R, "O_pi_q7_a.json")))["rows"] + json.load(open(os.path.join(R, "O_pi_q7_b.json")))["rows"]
out["O_pts"] = {}
for a in sorted({r["arm"] for r in rows}):
    k = "U" if a.startswith("g:") else a
    out["O_pts"][k] = {str(u): [r["acc"] for r in rows if r["arm"] == a and r["U"] == u] for u in (4, 8, 16, 32, 64)}
LOG_O = {"base": [0.467, 0.104, 0.059, 0.002, 0.002], "U": [0.911, 0.748, 0.780, 0.500, 0.559]}
for k, w in LOG_O.items():
    for u, x in zip((4, 8, 16, 32, 64), w):
        v = out["O_pts"][k][str(u)]; assert len(v) == 10 and abs(sum(v) / 10 - x) < 0.0011, (k, u, sum(v) / len(v), x)
# PREREG Q: per-query attention of the 16 source heads on stale and latest values, base and U (all keys; the attention measure
# has no ambiguity exclusion). Pooled share gain asserted against the logged +0.603.
out["Q_pts"] = {}; gains = []
for m in ("q7", "q14", "q3", "gm12", "l8", "m7"):
    rows = json.load(open(os.path.join(R, f"Q_{m}.json")))["rows"]
    out["Q_pts"][m] = [[r["base"]["stale"], r["base"]["latest"], r["U"]["stale"], r["U"]["latest"]] for r in rows]
    sh = lambda d: d["latest"] / max(d["latest"] + d["stale"], 1e-12)
    gains.append(sum(sh(r["U"]) - sh(r["base"]) for r in rows) / len(rows))
assert abs(sum(gains) / len(gains) - 0.603) < 0.0011, sum(gains) / len(gains)
# Entity-name trace by role (development contexts, exploratory; scripts/fc_roles.py output)
out["ROLES"] = {}
for m in ("q7", "l8"):
    d = json.load(open(os.path.join(R, f"ROLES_{m}.json")))["roles"]
    out["ROLES"][m] = {("para" if "fcpara" in f else "lex"): {k: v["per_token"] for k, v in r.items()} for f, r in d.items()}
LOG_Q = {"q7": (0.025, 0.275, 0.308, 0.692), "q14": (0.033, 0.500, 0.542, 0.925), "q3": (0.000, 0.142, 0.133, 0.742),
         "gm12": (0.138, 0.211, 0.333, 0.780), "l8": (0.000, 0.008, 0.000, 0.283), "m7": (0.000, 0.017, 0.009, 0.162)}
for m, w in LOG_Q.items():
    g = [out["Q"][m][a][0] for a in ("base", "U", "OT", "OA")]
    assert all(abs(x - y) < 0.0011 for x, y in zip(g, w)), (m, g, w)
# Teaser probe (descriptive re-measurement on the PREREG Q test streams, Qwen2.5-7B; docs/rii.md TEASER PROBE): attention of the 16
# source heads at the readout on each of the 24 updates' values (mean over 128 queries, 95% CI clustered by stream), the share of
# non-ambiguous queries whose top-1 token begins update i's value, and the full attention row of the first probed query (not
# selected). Asserted against the logged Q totals.
tp = json.load(open(os.path.join(R, "TP_q7.json")))["rows"]; assert len(tp) == 128
qlog = {(r["seed"], r["key"]): r for r in json.load(open(os.path.join(R, "Q_q7.json")))["rows"]}
out["TP"] = {"prof": {}, "pick": {}}
for a in ("base", "U"):
    for r in tp:
        g = qlog[(r["seed"], r["key"])][a]
        assert abs(sum(r[a]["upd"][:-1]) - g["stale"]) < 2e-3 and abs(r[a]["upd"][-1] - g["latest"]) < 2e-3 and r[a]["top1_latest"] == g["top1_latest"]
    U = len(tp[0][a]["upd"]); assert U == 24
    prof = []
    for i in range(U):
        by = defaultdict(list)
        for r in tp: by[r["seed"]].append(r[a]["upd"][i])
        prof.append(boot(list(by.values())))
    out["TP"]["prof"][a] = prof
    na = [r for r in tp if not r["ambiguous"]]
    pick = [0.0] * (U + 1)                          # last slot: top-1 token begins no value of this key
    for r in na:
        pk = r[a]["pick"]
        if pk:
            for i in pk: pick[i] += 1.0 / len(pk) / len(na)
        else: pick[U] += 1.0 / len(na)
    out["TP"]["pick"][a] = pick; out["TP"]["n_na"] = len(na)
    assert abs(pick[U - 1] - out["Q"]["q7"][a][0]) < 0.0011, (a, pick[U - 1])   # == logged top-1 latest (RESULTS Q)
out["TP"]["upd"] = {a: [[round(x, 6) for x in r[a]["upd"]] for r in tp] for a in ("base", "U")}   # stream order, all 128 queries
r0 = tp[0]; lo = max(0, min(r0["key_pos"]) - 40)
out["TP"]["ex"] = {"seed": r0["seed"], "key": r0["key"], "T": r0["T"], "nin": r0["nin"], "lo": lo, "upd_pos": r0["upd_pos"],
                   "key_pos": r0["key_pos"], "hist": r0["hist"], "base": r0["base"]["w"][lo:r0["nin"]], "U": r0["U"]["w"][lo:r0["nin"]],
                   "base_upd": r0["base"]["upd"], "U_upd": r0["U"]["upd"]}
# RM (scripts/retrieval_map.py, descriptive, same 128 keys): R[j][i] attention mass from mention j of the key to the value of update i
# while reading (16 retrieval heads, before the gate), F[i] final gated trace on that value; means over keys. Same keys as TP, same heads.
rm_ = json.load(open(os.path.join(R, "RM_q7.json"))); rmr = rm_["rows"]; assert len(rmr) == 128 and rm_["src"] == json.load(open(os.path.join(R, "TP_q7.json")))["src"]
assert [(r["seed"], r["key"], r["val_pos"]) for r in rmr] == [(r["seed"], r["key"], r["upd_pos"]) for r in tp]
out["RM"] = {"n": len(rmr), "R": [[round(sum(r["R"][j][i] for r in rmr) / 128, 5) for i in range(24)] for j in range(24)],
             "F": [round(sum(r["F"][i] for r in rmr) / 128, 5) for i in range(24)]}
print("RM mass on earlier values per mention", [round(sum(v), 3) for v in out["RM"]["R"]], "trace", out["RM"]["F"])
print("TP stale/latest means", {a: (round(sum(sum(r[a]["upd"][:-1]) for r in tp) / 128, 3), round(sum(r[a]["upd"][-1] for r in tp) / 128, 3)) for a in ("base", "U")})
print("TP pick latest", {a: round(out["TP"]["pick"][a][23], 3) for a in ("base", "U")}, "pick none", {a: round(out["TP"]["pick"][a][24], 3) for a in ("base", "U")})
json.dump(out, open(OUT, "w"), indent=1)
for m, d in out["Q"].items():
    print("Q", m, {a: tuple(round(x, 3) for x in v) for a, v in d.items()})
for m, d in out["B"].items():
    print("B", m, {a: (tuple(round(x, 3) for x in v["fc"]), tuple(round(x, 3) for x in v["pi"])) for a, v in d.items()})
print("wrote", OUT)

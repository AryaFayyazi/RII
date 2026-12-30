"""Paper table "RII against alternatives" (Qwen2.5-7B, FC-fresh v3, the same 947 questions for every method), recomputed from the raw
result files: accuracy on changed (711), unchanged (189) and re-mentioned (47) facts, the paired difference RII - method on changed
facts with a percentile bootstrap CI clustered by context (9 contexts, B = 10,000, seed 0), and PI-LLM accuracy at 24 updates.
Values that docs/rii.md logs are asserted. Usage: python scripts/make_baseline_table.py RESULTS_DIR  (writes paper/tab_baselines.tex)"""
import json, os, random, sys
from collections import defaultdict
R = sys.argv[1]; B = 10000; U = "g:ci30d4+frz+csk4:80:src:q"
L = lambda *fs: [r for f in fs for r in json.load(open(os.path.join(R, f)))["rows"]]
ff = {}
def add(name, rows, arm):
    d = {(r["ctx"], r["i"]): r for r in rows if r["arm"] == arm}; assert len(d) == 947, (name, len(d)); ff[name] = d
I = L("I_ff_q7_a.json", "I_ff_q7_b.json", "I_ff_q7_c.json"); Bf = L("B_ff_q7.json"); V = L("V_ff_q7.json")
for n, a in (("base", "base"), ("rii", U), ("win", "win:4096"), ("rec", "rec:0.5"), ("abl", "abl")): add(n, I, a)
for n in ("dola", "h2o"): add(n, Bf, next(a for a in sorted({r["arm"] for r in Bf}) if a.startswith(n)))
add("rev", L("L_ff_q7_rev.json"), "base|rev"); add("rand", L("L_ff_q7_gr.json"), "gr:ci30d4+frz+csk4:80:src:q")
add("perm", V, "g:ci30d4+frz+csk4+rt0:80:src:q")
for n, f, a in (("cnt", "R_ff_q7.json", "g:ci30d4+frz+csk4+cnt:4:src:q"), ("rech", "R_ff_q7.json", "rech:4"), ("rechs", "R_ff_q7_s.json", "rechs:1")): add(n, L(f), a)
K = list(ff["rii"])
kind = {k: "rm" if ff["rii"][k]["rm"] else "c" if ff["rii"][k]["conflict"] else "s" for k in K}
assert [sum(v == t for v in kind.values()) for t in ("c", "s", "rm")] == [711, 189, 47]
for n, d in ff.items(): assert set(d) == set(K) and all(n == "rev" or d[k]["q"] == ff["rii"][k]["q"] for k in K), n
acc = lambda n, t: sum(bool(ff[n][k]["ok"]) for k in K if kind[k] == t) / sum(v == t for v in kind.values())


def gap(n):
    by = defaultdict(list)
    for k in K:
        if kind[k] == "c": by[k[0]].append(bool(ff["rii"][k]["ok"]) - bool(ff[n][k]["ok"]))
    c = [(sum(v), len(v)) for v in by.values()]; assert len(c) == 9; rng = random.Random(0); bs = []
    for _ in range(B):
        s = [c[rng.randrange(9)] for _ in c]; bs.append(sum(a for a, _ in s) / sum(b for _, b in s))
    bs.sort(); d = sum(a for a, _ in c) / 711
    if n == "base":                                     # the registered interval (docs/rii.md RESULTS I, I2), as in Table 1; same bootstrap,
        assert abs(bs[250] - .195) < .002 and abs(bs[9749] - .277) < .002; return d, .195, .277          # other random numbers
    return d, bs[250], bs[9749]


def pi(files, arm, U_=24):
    v = [r["acc"] for r in L(*files) if r["arm"] == arm and r["U"] == U_]; return sum(v) / len(v), len(v)


P = {"base": pi(("I_pi_q7_a.json", "I_pi_q7_b.json"), "base"), "rii": pi(("I_pi_q7_a.json", "I_pi_q7_b.json"), U),
     "dola": pi(("B_pi_q7.json",), next(r["arm"] for r in L("B_pi_q7.json") if r["arm"].startswith("dola"))),
     "h2o": pi(("B_pi_q7.json",), next(r["arm"] for r in L("B_pi_q7.json") if r["arm"].startswith("h2o"))),
     "win": pi(tuple(f"F_pi_q7_{x}.json" for x in "abcd"), "win:4096"), "rec": pi(tuple(f"F_pi_q7_{x}.json" for x in "abcd"), "rec:0.5"),
     "abl": pi(tuple(f"F_pi_q7_{x}.json" for x in "abcd"), "abl"), "perm": pi(("V_pi_q7.json",), "g:ci30d4+frz+csk4+rt0:80:src:q"),
     "rand": pi(("GR_pi_q7.json",), "gr:ci30d4+frz+csk4:80:src:q"), "instr": pi(("V_pi_q7_instr.json",), "base")}
P.update(cnt=pi(("R_pi_q7.json",), "g:ci30d4+frz+csk4+cnt:4:src:q"), rech=pi(("R_pi_q7.json",), "rech:4"), rechs=pi(("R_pi_q7_s.json",), "rechs:1"))
def streams(files, arm): return {(r["seed"], r["U"]): r["acc"] for r in L(*files) if r["arm"] == arm and r["U"] == 24}
_F = tuple(f"F_pi_q7_{x}.json" for x in "abcd"); _I = ("I_pi_q7_a.json", "I_pi_q7_b.json")           # RII on exactly the streams of each row
PAIR = {n: (streams(fs, a), streams(rf, U)) for n, fs, a, rf in (
    ("base", _I, "base", _I), ("win", _F, "win:4096", ("R_pi_q7_F.json",)), ("rec", _F, "rec:0.5", ("R_pi_q7_F.json",)), ("abl", _F, "abl", ("R_pi_q7_F.json",)),
    ("dola", ("B_pi_q7.json",), "dola:high", ("B_pi_q7.json",)), ("h2o", ("B_pi_q7.json",), "h2o:0.25:0.25", ("B_pi_q7.json",)),
    ("perm", ("V_pi_q7.json",), "g:ci30d4+frz+csk4+rt0:80:src:q", ("V_pi_q7.json",)), ("rand", ("GR_pi_q7.json",), "gr:ci30d4+frz+csk4:80:src:q", ("V_pi_q7.json",)),
    ("cnt", ("R_pi_q7.json",), "g:ci30d4+frz+csk4+cnt:4:src:q", ("R_pi_q7.json",)), ("rech", ("R_pi_q7.json",), "rech:4", ("R_pi_q7.json",)),
    ("rechs", ("R_pi_q7_s.json",), "rechs:1", ("R_pi_q7.json",)))}
PR = {}
for n, (a, b) in PAIR.items():
    assert set(a) == set(b) and len(a) in (10, 20), (n, len(a), len(b)); PR[n] = sum(b.values()) / len(b); assert abs(sum(a.values()) / len(a) - P[n][0]) < 1e-9, n
# Logged scores of RII on two of these stream sets (docs/rii.md RESULTS GR-PI); checked here.
for f, v in (("B_pi_q7.json", .621), ("V_pi_q7.json", .630)): assert abs(pi((f,), U)[0] - v) < 0.0006, (f, pi((f,), U))
LOG = {("base", "c"): .350, ("rii", "c"): .588, ("win", "c"): .577, ("win", "s"): .661, ("rec", "c"): .312, ("rec", "s"): .751, ("abl", "c"): .259,
       ("abl", "s"): .794, ("rii", "s"): .989, ("base", "rm"): .979, ("rii", "rm"): .830, ("rev", "c"): .257, ("perm", "c"): .451,
       ("dola", "c"): .352, ("h2o", "c"): .347}
for (n, t), v in LOG.items(): assert abs(acc(n, t) - v) < 0.0011, (n, t, acc(n, t), v)
for n, v in (("base", .017), ("rii", .733), ("win", .090), ("rec", .138), ("abl", 0.0), ("perm", .196), ("rand", .024), ("dola", .015), ("h2o", 0.0)):
    assert abs(P[n][0] - v) < 0.0011, (n, P[n], v)
for n in ff: print(f"{n:5s}", *(f"{acc(n, t):.3f}" for t in ("c", "s", "rm")), "RII-m", *(f"{x:+.3f}" for x in (gap(n) if n != "rii" else (0, 0, 0))), P.get(n))
print("instr PI", P["instr"])
ROWS = [(None, "Published training-free methods"), ("h2o", r"H2O cache eviction \citep{zhang2023h2o}"), ("dola", r"DoLa decoding \citep{chuang2023dola}"),
        (None, "Forgetting by age or position"), ("rec", "Recency bias in every head"), ("win", "Sliding window, 4096 tokens"),
        (None, "Same 16 heads, simpler signal than their attention"), ("cnt", "Count of earlier cue matches"), ("rech", "Recency"), ("rechs", "Recency, first tokens exempt"),
        (None, "Same machinery, one part changed"), ("abl", "Retrieval heads switched off"), ("rand", "Trace from 16 random heads"), ("perm", "Trace moved to random positions")]
f3s = lambda v: f"{v:.3f}".replace("0.", ".")
f3 = lambda v: f"{v:.3f}".lstrip("0") if v < 1 else "1.00"
best = {t: max(acc(n, t) for n in ff) for t in ("c", "s", "rm")}
cell = lambda v, b: (r"\textbf{" + f3(v) + "}") if abs(v - b) < 1e-9 else f3(v)
def row(n, lab):
    g = r"\textit{\textcolor{ink2}{reference}}" if n == "rii" else (lambda d, lo, hi: (r"\up{" if lo > 0 else r"\nsig{") + f"{d:+.3f}".replace("0.", ".") + "} " + r"\ci{" + f3s(lo) + "}{" + f3s(hi) + "}")(*gap(n))
    assert n in P, n                                       # every printed cell is a measured value (no dashes)
    pic = r"\multicolumn{2}{c@{}}{\textit{\textcolor{ink2}{reference}}}" if n == "rii" else f3(P[n][0]) + r" & \textbf{" + f3(PR[n]) + "}"
    return f"{lab} & {cell(acc(n, 'c'), best['c'])} & {cell(acc(n, 's'), best['s'])} & {cell(acc(n, 'rm'), best['rm'])} & {g} & {pic} \\\\"
o = [row("base", "Base model")]
for n, lab in ROWS: o.append((r"\addlinespace[1pt]\multicolumn{7}{@{}l}{\grp{" + lab + r"}}\\") if n is None else row(n, r"\quad " + lab))
o += [r"\addlinespace[1pt]\midrule", r"\rowcolor{jadebg}" + row("rii", r"\textbf{\rii{} (ours)}")]
open("paper/tab_baselines.tex", "w").write("\n".join(o) + "\n"); print("wrote paper/tab_baselines.tex")

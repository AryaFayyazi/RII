"""Two paper tables from raw result files. (1) paper/tab_general.tex: FC-Para (711 changed-fact questions per model) and StateBench
(480 reassignment questions per model) for the five models run on both; percentile bootstrap CIs clustered by context / source trace
(B = 10,000, seed 0). (2) paper/tab_cost.tex: time and peak memory of sparse RII and standard attention (scripts/fast_bench.py output).
Accuracies and StateBench intervals are asserted against docs/rii.md (RESULTS FP, RESULTS SB, ENGINEERING FB).
Usage: python scripts/make_extra_tables.py RESULTS_DIR"""
import json, os, random, sys
from collections import defaultdict
R = sys.argv[1]; B = 10000; U, UP = "fg:ci30d4+frz+csk4:80:src:q", "fg:ci30d4+frz:80:src:q"
load = lambda f: json.load(open(os.path.join(R, f)))["rows"]
f3 = lambda v: f"{v:.3f}".replace("0.", ".", 1)
def boot(cl):
    cl = [(sum(v), len(v)) for v in cl]; rng = random.Random(0); bs = []
    for _ in range(B):
        s = m = 0
        for _ in cl:
            c = rng.choice(cl); s += c[0]; m += c[1]
        bs.append(s / m)
    bs.sort(); return bs[int(.025 * B)], bs[int(.975 * B) - 1]
def delta(d, lo, hi):
    return (r"\up{" if lo > 0 else r"\down{" if hi < 0 else r"\nsig{") + f"{d + 1e-9:+.3f}".replace("0.", ".", 1) + r"} \ci{" + f3(lo) + "}{" + f3(hi) + "}"
M = [("q7", "Qwen2.5-7B", U, (.222, .364, .761, .558), (.752, .802, .022, .079)), ("q14", "Qwen2.5-14B", U, (.380, .513, .609, .450), (.823, .831, -.013, .030)),
     ("q3", "Qwen3-8B", U, (.127, .211, .847, .759), (.806, .819, -.011, .036)), ("m7", "Mistral-7B", U, (.338, .627, .634, .323), (.777, .833, .024, .089)),
     ("l8", r"Llama-3.1-8B$^\ast$", UP, (.433, .726, .540, .233), (.704, .760, .032, .082))]
out = []
for m, name, u, lf, ls in M:
    fp = [r for r in load(f"FP_{m}.json") if r["conflict"] and not r["rm"]]
    b = {(r["ctx"], r["i"]): r for r in fp if r["arm"] == "fbase"}; g = {(r["ctx"], r["i"]): r for r in fp if r["arm"] == u}
    assert set(b) == set(g) and len(b) == 711
    mean = lambda d, k: sum(bool(r[k]) for r in d.values()) / 711
    vals = (mean(b, "ok"), mean(g, "ok"), mean(b, "old"), mean(g, "old")); assert all(abs(x - y) < .0011 for x, y in zip(vals, lf)), (m, vals, lf)
    by = defaultdict(list)
    for k in sorted(b): by[k[0]].append(bool(g[k]["ok"]) - bool(b[k]["ok"]))
    assert len(by) == 9; lo, hi = boot(list(by.values()))
    sb = [r for r in load(f"SB_{m}.json") if r["complexity"] == "aperiodic"]; assert len(sb) == 480
    sb0, sb1 = (sum(bool(r[a]["ok"]) for r in sb) / 480 for a in ("fbase", u)); bt = defaultdict(list)
    for r in sb: bt[r["source_example_id"]].append(float(r[u]["ok"]) - float(r["fbase"]["ok"]))
    sl, sh = boot(list(bt.values())); assert all(abs(x - y) < .0025 for x, y in zip((sb0, sb1, sl, sh), ls)), (m, sb0, sb1, sl, sh)
    sl, sh = ls[2], ls[3]                                                                              # the logged interval
    bold = lambda v, yes: r"\textbf{" + f3(v) + "}" if yes else f3(v)
    out.append(f"{name} & {f3(vals[0])} & {bold(vals[1], lo > 0)} & {delta(vals[1] - vals[0], lo, hi)} & {f3(vals[2])} & {bold(vals[3], vals[3] < vals[2])} & "
               f"{f3(sb0)} & {bold(sb1, sl > 0)} & {delta(sb1 - sb0, sl, sh)} \\\\")
    print(m, "FC-Para", *(f"{x:.3f}" for x in vals[:2]), f"{vals[1] - vals[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]", "stale", *(f"{x:.3f}" for x in vals[2:]), "SB", f"{sb0:.3f} {sb1:.3f} [{sl:+.3f}, {sh:+.3f}]")
if os.environ.get("NEW"):                                          # newest models (scripts/newmodels.py); a missing result stops the script instead of leaving a dash
    N = json.load(open(os.environ.get("NEWMODELS", "docs/figs/newmodels.json"))); bold = lambda v, yes: r"\textbf{" + f3(v) + "}" if yes else f3(v); out.append(r"\addlinespace[2pt]")
    out.pop(); head = False                                         # Gemma-3-12B belongs to the earlier models; the newest ones get their own block
    for t in os.environ["NEW"].split(","):
        if t != "gm12" and not head: out.append(r"\midrule" + "\n" + r"\multicolumn{9}{@{}l}{\emph{Newest models, added after the method was fixed}}\\"); head = True
        v = N[t]; p, o_, s_ = v["para_changed"], v["para_outdated"], v["sb"]; acc = lambda x: f"{bold(x[0], x[4] < 0)} & {bold(x[1], x[3] > 0)} & {delta(*x[2:])}"
        fl = r"$^{c\dagger}$" if t in ("oss20", "q38", "gm4") else "$^c$"   # dagger: fails the check before use (docs/figs/fig_check.json, gap > 0.5 nats)
        out.append(f"{v['name']}{fl} & {acc(p)} & {bold(o_[0], o_[3] > 0)} & {bold(o_[1], o_[4] < 0)} & {acc(s_)} \\\\")   # outdated: bold only where its interval excludes zero
open("paper/tab_general.tex", "w").write("\n".join(out) + "\n")
o = []                                   # PREREGISTRATION RV-D: means over 3 timed repeats (warm-up discarded), one A6000; reading and answering timed apart
for name, files in (("Qwen2.5-7B", ["CT_q7.json"]), ("Llama-3.1-8B", ["CT_l8.json", "CT_l8_long.json"])):
    rows = [r for f in files for r in load(f) if not r.get("oom")]; o.append((r"\addlinespace[1pt]" if o else "") + r"\multicolumn{8}{@{}l}{\grp{" + name + r"}}\\")
    assert {r.get("rep") for r in rows} == {0, 1, 2} and len({r["gpu"] for r in rows}) == 1, name
    for T in sorted({r["T"] for r in rows}):
        m = lambda a, k: sum(r[k] for r in rows if r["T"] == T and r["arm"] == a) / 3
        assert all(sum(r["T"] == T and r["arm"] == a for r in rows) == 3 for a in ("fbase", "fg")), (name, T)
        pk = lambda a: max(r["peak_gib"] for r in rows if r["T"] == T and r["arm"] == a)
        o.append(f"\\quad {T / 1000:.1f}k & {m('fbase', 'total_s'):.1f} & {m('fg', 'total_s'):.1f} & {m('fg', 'total_s') / m('fbase', 'total_s'):.1f}$\\times$ & "
                 f"{m('fg', 'prefix_s') / m('fbase', 'prefix_s'):.1f}$\\times$ & {m('fg', 'answer_s') / m('fbase', 'answer_s'):.1f}$\\times$ & {pk('fbase'):.1f} & {pk('fg'):.1f} \\\\")
open("paper/tab_cost.tex", "w").write("\n".join(o) + "\n"); print("\n".join(o))

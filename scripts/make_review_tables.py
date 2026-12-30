"""Appendix tables for PREREGISTRATIONS NS (RII without the sink rule) and MC (chats), from the outputs of ns_analyze.py and mem_analyze.py.
Every registered model must be present. Usage: python scripts/make_review_tables.py NS_analysis.json MC_analysis.json OUT_DIR
(writes OUT_DIR/tab_sink.tex and OUT_DIR/tab_chat.tex; '-' skips a table)"""
import json, os, sys
NAME = dict(q7="Qwen2.5-7B", q14="Qwen2.5-14B", q72="Qwen2.5-72B", q3="Qwen3-8B", q30="Qwen3-30B-A3B", m7="Mistral-7B", l8="Llama-3.1-8B", gm12="Gemma-3-12B",
            gm27="Gemma-3-27B", oss20="gpt-oss-20b", muse30="Muse-Glimmer-30B", q38="Qwen3.8-27B", gm4="Gemma-4-31B")
FAIL = {"oss20", "q38", "gm4"}; NS = "q14 q72 q3 q30 m7 gm12 gm27 muse30 oss20 q38 gm4".split(); MC = "q7 q14 q3 m7 l8 gm12".split()
f3 = lambda v: f"{v:.3f}".replace("0.", ".", 1) if v < .9995 else "1.00"
s3 = lambda v: f"{v:+.3f}".replace("0.", ".", 1)


def diff(x):
    d, lo, hi = x; tag = r"\up" if lo > 0 else r"\down" if hi < 0 else r"\nsig"
    return tag + "{" + s3(d) + "} " + r"\ci{" + s3(lo).lstrip("+") + "}{" + s3(hi).lstrip("+") + "}"


def write(name, rows): open(os.path.join(sys.argv[3], name), "w").write("\n".join(rows) + "\n"); print(name); print("\n".join(rows))


if sys.argv[1] != "-":
    D = json.load(open(sys.argv[1])); assert set(D) == set(NS), sorted(D)
    write("tab_sink.tex", [NAME[t] + (r"$^\dagger$" if t in FAIL else "") + " & " + " & ".join(x for k in ("pi", "changed", "stable") for x in (f3(D[t][k]["rii"]), f3(D[t][k]["nosink"]), diff(D[t][k]["diff"]))) + r" \\" for t in NS])
if sys.argv[2] != "-":
    D = json.load(open(sys.argv[2])); assert set(D) == {*MC, "pooled"}, sorted(D); rows = []
    for t in MC:
        c = D[t]["cost"]
        rows.append(NAME[t] + {"l8": r"$^\ast$", "gm12": r"$^b$"}.get(t, "") + " & " + " & ".join(x for k in ("changed", "stable") for x in (*(f3(D[t][k]["acc"][a]) for a in ("base", "rii", "rw")), diff(D[t][k]["rii-base"]))) + f" & {c['rii'][0] - c['base'][0]:.1f} & {c['rewrite']['sec']:.0f}" + r" \\")
    rows += [r"\midrule", "Mean & " + " & ".join(x for k in ("changed", "stable") for x in (*(f3(sum(D[t][k]["acc"][a] for t in MC) / len(MC)) for a in ("base", "rii", "rw")), diff(D["pooled"][f"{k} rii-base"]))) + r" & & \\"]
    write("tab_chat.tex", rows)

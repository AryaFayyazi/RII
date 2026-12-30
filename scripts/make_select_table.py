"""Table of study SEL (Appendix C). Usage: make_select_table.py SEL_analysis.json paper/tab_select.tex"""
import json, sys
R = json.load(open(sys.argv[1])); f = lambda x: f"{x:.3f}".lstrip("0")
ROWS = [("base", "Base"), ("rii", r"\rii{}"), ("ans", r"\rii{}, only while answering"), ("super", r"\quad outdated facts only (oracle)"), ("rel", r"\quad facts of the asked attribute only"), ("ent", r"\quad marks made at facts about the asked person only")]
with open(sys.argv[2], "w") as o:
    for a, n in ROWS:
        o.write(n + " & " + " & ".join(f(R[f"{t}/{k}"]["acc"][a]) for t in ("q15", "q17", "mean") for k in ("changed", "kept")) + r" \\" + "\n")

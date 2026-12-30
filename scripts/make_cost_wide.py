"""Transposed, full-width form of Table 4 for the one-column appendix. Reads paper/tab_cost.tex (written by scripts/make_extra_tables.py
from the fast_bench.py output) and writes paper/tab_cost_wide.tex; no number is recomputed, each cell is copied.
Usage: python scripts/make_cost_wide.py"""
import re
rows, model = {}, None
for line in open("paper/tab_cost.tex"):
    m = re.search(r"\\grp\{([^}]*)\}", line)
    if m: model = m.group(1); rows[model] = []; continue
    if "&" in line:
        c = [x.strip() for x in line.replace("\\\\", "").split("&")]; rows[model].append([c[0].replace("\\quad", "").strip()] + c[1:])
ms = list(rows); n = [len(rows[m]) for m in ms]
o = [r"\begin{tabularx}{\textwidth}{@{}l*{%d}{>{\raggedleft\arraybackslash}X}@{}}" % sum(n), r"\toprule"]
o.append(" & " + " & ".join(rf"\multicolumn{{{k}}}{{c}}{{\textbf{{{m}}}}}" for m, k in zip(ms, n)) + r" \\")
s = 2; cm = []
for k in n: cm.append(rf"\cmidrule(lr){{{s}-{s + k - 1}}}"); s += k
o.append("".join(cm)); o.append("Tokens & " + " & ".join(r[0] for m in ms for r in rows[m]) + r" \\"); o.append(r"\midrule")
for i, (lab, hl) in enumerate([("Time (s), standard", 0), (r"Time (s), \rii{}", 1), (r"Ratio of times", 0), (r"\quad reading the context", 0), (r"\quad writing the answer", 0), ("Memory (GiB), standard", 0), (r"Memory (GiB), \rii{}", 1)]):
    if i == 5: o.append(r"\addlinespace[2pt]")
    o.append((r"\rowcolor{jadebg}" if hl else "") + lab + " & " + " & ".join(r[i + 1] for m in ms for r in rows[m]) + r" \\")
o += [r"\bottomrule", r"\end{tabularx}"]
open("paper/tab_cost_wide.tex", "w").write("\n".join(o) + "\n"); print("\n".join(o))

"""Traceability check: every decimal number in paper/main.tex must occur in docs/rii.md (the project log) or in
results/rii/B_analysis.txt. Prints numbers not found, with their line in main.tex. Formats normalised: leading +/−/-, a leading
zero ('.733' == '0.733'), unicode minus. Graphics options ([width=W]) are skipped. A number not found verbatim is
reported as ROUNDED (not a miss) only if some logged number with more decimals rounds to it; such lines are listed for review."""
import re, sys
tex = open("paper/main.tex").read(); log = open("docs/rii.md").read().replace("−", "-")
try: log += open("/path/to/results/rii/B_analysis.txt").read()
except FileNotFoundError: pass
lognums = set()
for m in re.finditer(r"(?<![\d.])(\d*\.\d+)", log): v = m.group(1); lognums.add(v if not v.startswith(".") else "0" + v)
def rounds_from_log(v0):
    nd = len(v0.split(".")[1])
    return any(len(x.split(".")[1]) > nd and f"{float(x):.{nd}f}" == v0 for x in lognums)


miss, rnd = [], []
for i, line in enumerate(tex.splitlines(), 1):
    if line.lstrip().startswith("%"): continue
    line = re.sub(r"\\renewcommand{\\arraystretch}\{[^}]*\}", "", line)
    line = re.sub(r"\\includegraphics\[[^\]]*\]", "", line)
    for m in re.finditer(r"(?<![\d.\w])(\d*\.\d+)", line):
        v = m.group(1); v0 = v if not v.startswith(".") else "0" + v
        if v0 in lognums: continue
        (rnd if rounds_from_log(v0) else miss).append((i, v, line.strip()[:110]))
for i, v, l in rnd: print(f"ROUNDED L{i}: {v}   | {l}")
for i, v, l in miss: print(f"MISS L{i}: {v}   | {l}")
print(f"{len(miss)} numbers not found in the log", file=sys.stderr)

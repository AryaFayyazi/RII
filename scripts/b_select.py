"""PREREGISTRATION B dev selection (written before any B data). For one model, read the dev PI (pi_run.py) and FC v1 dev
(fcfresh_run.py) files and choose, separately for each baseline family, the setting with the highest dev score
= (mean strict PI accuracy + FC conflict accuracy) / 2 (conflict: r["conflict"] and not rm). Ties: the first listed
(smaller H2O budget; DoLa "high" before "low"). Prints "<h2o arm> <dola arm>" on stdout; the table on stderr."""
import json, sys
from statistics import mean
pi, ff = (json.load(open(f))["rows"] for f in sys.argv[1:3])
arms = [a for a in dict.fromkeys(r["arm"] for r in pi) if any(r["arm"] == a for r in ff)]; score = {}   # arms present in both files
for a in arms:
    p = mean(r["acc"] for r in pi if r["arm"] == a)
    c = mean(r["ok"] for r in ff if r["arm"] == a and r["conflict"] and not r.get("rm"))
    s = mean(r["ok"] for r in ff if r["arm"] == a and not r["conflict"] and not r.get("rm"))
    score[a] = (p + c) / 2; print(f"{a:24s} PI {p:.3f}  FC conflict {c:.3f}  static {s:.3f}  score {score[a]:.3f}", file=sys.stderr)
best = lambda fam: max((a for a in arms if a.startswith(fam)), key=lambda a: (score[a], -arms.index(a)))
print(best("h2o:"), best("dola:"))

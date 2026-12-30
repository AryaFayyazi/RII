"""PREREGISTRATION R (docs/rii.md): choose the strength of each new control on development data only.
For each control family (cnt: count trace; rech: recency in the 16 retrieval heads) pick the setting with the highest
  PI-LLM accuracy (dev seeds 0-4, 24 updates)  +  FC-Fresh changed-fact accuracy (fcfresh_v1 dev).
This rule is generous to the controls: their cost on unchanged facts is ignored here and reported at test. Ties: smaller value.
Usage: python scripts/r_select.py DEV_PI.json DEV_FF.json OUT.json"""
import json, sys
pi, ff, out = sys.argv[1:4]
P = json.load(open(pi))["rows"]; F = json.load(open(ff))["rows"]
arms = sorted({r["arm"] for r in P} & {r["arm"] for r in F})
def val(a): return float(a.split(":")[2] if a.startswith("g:") else a.split(":")[1])
def fam(a): return "cnt" if "+cnt" in a else "rech" if a.startswith("rech:") else "rechs" if a.startswith("rechs:") else None
score = {}
for a in arms:
    p = [r["acc"] for r in P if r["arm"] == a and r["U"] == 24]; c = [r["ok"] for r in F if r["arm"] == a and r["conflict"] and not r.get("rm")]
    assert len(p) == 5 and len(c) > 0, (a, len(p), len(c))
    score[a] = (sum(p) / len(p), sum(c) / len(c))
sel = {}
for f in [f for f in ("cnt", "rech", "rechs") if any(fam(a) == f for a in score)]:
    c = sorted((a for a in score if fam(a) == f), key=val)
    assert c, f
    best = max(c, key=lambda a: (round(sum(score[a]), 9), -val(a)))
    sel[f] = best
    for a in c: print(f"{f:4s} {a:34s} PI {score[a][0]:.3f}  FC changed {score[a][1]:.3f}  sum {sum(score[a]):.3f}" + ("  <- chosen" if a == best else ""))
json.dump(dict(selected=sel, score={a: list(v) for a, v in score.items()}), open(out, "w"), indent=1)
print("selected", sel)

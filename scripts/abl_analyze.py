"""PREREGISTRATION RV-B (docs/rii.md): which parts of RII are needed. New arms run on the streams and questions of the controls of record
(R_pi_TAG: PI-LLM seeds 400-409; R_ff_TAG: FC-Fresh test3), whose base and RII rows are reused; item identity is asserted.
Per arm: PI-LLM accuracy (strict, per stream) and FC-Fresh accuracy on changed, unchanged and re-mentioned facts; differences to base and to
RII with 95% percentile bootstrap intervals (B = 10,000, seed 0; streams resampled for PI-LLM, contexts for FC-Fresh).
Usage: python scripts/abl_analyze.py RESULTS_DIR TAG [OUT.json]   (reads R_pi_TAG, R_ff_TAG, RV_pi_TAG, RV_ff_TAG)"""
import json, random, sys
from collections import defaultdict
B = 10000; R, t = sys.argv[1], sys.argv[2]; L = lambda f: json.load(open(f"{R}/{f}.json"))["rows"]
U = "g:ci30d4+frz:80:src:q" if t == "l8" else "g:ci30d4+frz+csk4:80:src:q"
kind = lambda r: "re-mentioned" if r.get("rm") else "changed" if r["conflict"] else "unchanged"


def boot(cl):
    """cl: list of clusters, each a list of paired differences -> (mean of all items, lo, hi), clusters resampled."""
    rng = random.Random(0); f = lambda c: sum(sum(x) for x in c) / sum(len(x) for x in c); bs = sorted(f([cl[rng.randrange(len(cl))] for _ in cl]) for _ in range(B))
    return f(cl), bs[int(.025 * B)], bs[int(.975 * B) - 1]


pi = defaultdict(dict)
for r in L(f"R_pi_{t}") + L(f"RV_pi_{t}"): pi[r["arm"]][r["seed"]] = r["acc"]
ff = defaultdict(dict)
for r in L(f"R_ff_{t}") + L(f"RV_ff_{t}"): ff[r["arm"]][(r["ctx"], r["i"])] = r
seeds = sorted(pi["base"]); items = sorted(ff["base"])
new = sorted({r["arm"] for r in L(f"RV_ff_{t}")} | {r["arm"] for r in L(f"RV_pi_{t}")})
out = {}
for arm in ["base", U] + new:
    assert sorted(pi[arm]) == seeds and sorted(ff[arm]) == items and all(ff[arm][q]["gold"] == ff["base"][q]["gold"] for q in items), (t, arm, "items differ")
    e = out[arm] = dict(pi=sum(pi[arm].values()) / len(seeds))
    for kd in ("changed", "unchanged", "re-mentioned"):
        qs = [q for q in items if kind(ff["base"][q]) == kd]; e[kd] = sum(ff[arm][q]["ok"] for q in qs) / len(qs)
    for ref in ("base", U):
        if arm == ref: continue
        e[f"pi-{'base' if ref == 'base' else 'RII'}"] = boot([[pi[arm][s] - pi[ref][s]] for s in seeds])
        for kd in ("changed", "unchanged"):
            cl = defaultdict(list); [cl[q[0]].append(int(ff[arm][q]["ok"]) - int(ff[ref][q]["ok"])) for q in items if kind(ff["base"][q]) == kd]
            e[f"{kd}-{'base' if ref == 'base' else 'RII'}"] = boot(list(cl.values()))
f3 = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
for arm, e in out.items():
    print(f"{t} {arm:34s} PI {e['pi']:.3f}  changed {e['changed']:.3f}  unchanged {e['unchanged']:.3f}  re-mentioned {e['re-mentioned']:.3f}"
          + ("" if arm in ("base", U) else f"\n{'':37s}vs RII: PI {f3(e['pi-RII'])}  changed {f3(e['changed-RII'])}  unchanged {f3(e['unchanged-RII'])}"))
if len(sys.argv) > 3: json.dump(out, open(sys.argv[3], "w"), indent=1)

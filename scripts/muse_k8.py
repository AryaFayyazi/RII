"""PREREGISTRATION RV-C (docs/rii.md): Muse-Glimmer-30B with the calibrated K = 8 (KS_pick_muse30, chosen on K-Cal only), paired with its base rows of
record and with its K = 16 rows of record. PI-LLM seeds 500-509 (streams resampled) and FC-Para test3 (contexts resampled); B = 10,000, seed 0. Descriptive.
Usage: python scripts/muse_k8.py RESULTS_DIR [OUT.json]   (written before its data)"""
import json, os, random, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pi_tolerant import tolerant
from std.pidata import stream
R = sys.argv[1]; B = 10000; U = "g:ci30d4+frz+csk4:80:src:q"; L = lambda f: json.load(open(f"{R}/{f}.json"))["rows"]; out = {}


def boot(cl):
    rng = random.Random(0); f = lambda c: sum(sum(x) for x in c) / sum(len(x) for x in c)
    bs = sorted(f([cl[rng.randrange(len(cl))] for _ in cl]) for _ in range(B)); return f(cl), bs[250], bs[9749]


def show(name, a, b, d): out[name] = dict(ref=a, k8=b, diff=d); print(f"{name:34s} {a:.3f} -> {b:.3f}  {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")


rec, new = L("S_pi_muse30"), L("RV_pi_muse30_k8"); by = lambda rows, arm: {r["seed"]: r for r in rows if r["arm"] == arm and r["U"] == 24}
k8 = by(new, U); assert sorted(k8) == list(range(500, 510))
for ref, rn in (("base", "base"), (U, "K=16")):
    a = by(rec, ref); assert set(a) == set(k8) and all(a[s]["T"] == k8[s]["T"] for s in a)
    for n, f in (("strict", lambda r: r["acc"]), ("tolerant", lambda r: tolerant(r["ans"], stream(46, 24, r["seed"]))[0]), ("outdated", lambda r: r["old"])):
        show(f"PI-LLM {n}, vs {rn}", sum(map(f, a.values())) / 10, sum(map(f, k8.values())) / 10, boot([[f(k8[s]) - f(a[s])] for s in sorted(a)]))
rec, new = L("FP_muse30"), L("RV_fp_muse30_k8"); q = lambda rows, arm: {(r["ctx"], r["i"]): r for r in rows if r["arm"] == arm}
k8 = q(new, U); assert len(k8) == 947
for ref, rn in (("base", "base"), (U, "K=16")):
    a = q(rec, ref); assert set(a) == set(k8) and all(a[x]["q"] == k8[x]["q"] and a[x]["gold"] == k8[x]["gold"] for x in a)
    for n, sel in (("changed", lambda r: not r["rm"] and r["conflict"]), ("unchanged", lambda r: not r["rm"] and not r["conflict"]), ("re-mentioned", lambda r: r["rm"])):
        ks = [x for x in a if sel(a[x])]; cl = defaultdict(list); [cl[x[0]].append(int(k8[x]["ok"]) - int(a[x]["ok"])) for x in ks]
        show(f"FC-Para {n} (n={len(ks)}), vs {rn}", sum(a[x]["ok"] for x in ks) / len(ks), sum(k8[x]["ok"] for x in ks) / len(ks), boot(list(cl.values())))
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"), indent=1)

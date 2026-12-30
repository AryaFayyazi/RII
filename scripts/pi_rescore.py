"""POST-HOC lenient re-scoring of PI answers (not preregistered): a key's reported value is the text after the last
'<key> is ' (or '<key>: ') up to the next ',', ';', '.', or newline. Applied identically to every arm."""
import argparse, json, re, sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from std import pidata
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--ref", required=True); ap.add_argument("--vs", nargs="+", default=[])
a = ap.parse_args(); rows = [r for f in a.files for r in json.load(open(f))["rows"]]
def lenient(ans, s):
    ok = 0; low = ans.lower()
    for k in s["keys"]:
        hits = [m.end() for m in re.finditer(re.escape(k.lower()) + r"(?: is|:) ", low)]
        if not hits: continue
        v = re.split(r"[,;.\n]", low[hits[-1]:])[0].strip().strip("'\"")
        ok += v == s["gold"][k].lower()
    return ok / len(s["keys"])
acc = collections.defaultdict(dict); cache = {}
for r in rows:
    key = (r["seed"], r["U"]); s = cache.get(key) or cache.setdefault(key, pidata.stream(46, r["U"], r["seed"]))
    acc[r["arm"]][key] = lenient(r["ans"], s)
for arm in [a.ref] + a.vs: print(f"{arm:14s} lenient acc={np.mean(list(acc[arm].values())):.3f} n={len(acc[arm])}")
rng = np.random.default_rng(0)
for arm in a.vs:
    ks = sorted(set(acc[a.ref]) & set(acc[arm])); d = np.array([acc[a.ref][k] - acc[arm][k] for k in ks])
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    print(f"{a.ref} - {arm}: {d.mean():+.3f} [{np.quantile(bs,.025):+.3f}, {np.quantile(bs,.975):+.3f}]")

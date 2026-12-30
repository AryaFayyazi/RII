"""Paired comparison of PI arms over streams: mean accuracy per arm, differences with 95% bootstrap CIs (resampling
streams), and answer-position breakdown (first / latest / recent-old / other / missing)."""
import argparse, collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from std import pidata

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--ref", required=True)
ap.add_argument("--vs", nargs="+", required=True); ap.add_argument("--U", type=int, default=None); ap.add_argument("--keys", type=int, default=46)
ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--lenient", type=int, default=0, help="1: score with the format-robust scorer (scripts/pi_rescore.py lenient(): value after "
                "the last '<key> is ' or '<key>: '), identically for every arm")
a = ap.parse_args()


def lenient(ans, s):                                       # identical to scripts/pi_rescore.py
    ok = 0; low = ans.lower()
    for k in s["keys"]:
        hits = [m.end() for m in re.finditer(re.escape(k.lower()) + r"(?: is|:) ", low)]
        if not hits: continue
        v = re.split(r"[,;.\n]", low[hits[-1]:])[0].strip().strip("'\"")
        ok += v == s["gold"][k].lower()
    return ok / len(s["keys"])


acc = collections.defaultdict(dict); rows = []
for f in a.files:
    for r in json.load(open(f))["rows"]:
        if a.U is None or r["U"] == a.U:
            sc = lenient(r["ans"], pidata.stream(a.keys, r["U"], r["seed"])) if a.lenient else r["acc"]
            acc[r["arm"]][(r["seed"], r["U"])] = sc; rows.append(r)


def pos(r):
    s = pidata.stream(a.keys, r["U"], r["seed"]); c = collections.Counter()
    rep = {k.strip().lower(): v.strip().rstrip(".").lower() for k, v in re.findall(r"[Tt]he current value of (.+?) is (.+?)(?:\.\s|\.$|\n|$)", r["ans"])}
    for k in s["keys"]:
        v = rep.get(k.lower()); h = [x.lower() for x in s["hist"][k]]
        if v is None: c["miss"] += 1
        elif v not in h: c["other"] += 1
        else:
            i = h.index(v); c["latest" if i == len(h) - 1 else "first" if i == 0 else "recent(-5..-2)" if i >= len(h) - 5 else "old"] += 1
    return c


rng = np.random.default_rng(0)
for arm in [a.ref] + a.vs:
    c = collections.Counter()
    for r in rows:
        if r["arm"] == arm: c += pos(r)
    n = sum(c.values()) or 1
    print(f"{arm:16s} n={len(acc[arm]):3d} acc={np.mean(list(acc[arm].values())):.3f}  " + " ".join(f"{k}={v/n:.2f}" for k, v in sorted(c.items())))
for arm in a.vs:
    ks = sorted(set(acc[a.ref]) & set(acc[arm]))
    d = np.array([acc[a.ref][k] - acc[arm][k] for k in ks])
    bs = d[rng.integers(0, len(d), (a.B, len(d)))].mean(1)
    print(f"{a.ref} - {arm}: {d.mean():+.3f}  95% CI [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}]  "
          f"(n={len(d)}; wins {int((d > 0).sum())}, ties {int((d == 0).sum())}, losses {int((d < 0).sum())})")

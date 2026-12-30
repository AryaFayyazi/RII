"""PI-LLM scorer that also reads markdown (amendment S-A2, docs/rii.md; fixed before any PI test data of gpt-oss-20b or Muse). It is the lenient scorer
of scripts/pi_rescore.py with two additions, the same for every arm and model: '*' and '`' are removed first, and a table row '| key | value |' counts as a
report of that key. The last report of a key counts. Prints strict, lenient and markdown accuracy, the stale and missing rates of the markdown scorer, the share of refusals
(answers that name no key at all), and arm - base with a 95% bootstrap interval over streams (B = 10,000, seed 0).
Usage: python scripts/pi_table_score.py FILE.json [FILE.json ...]  (all files: one model)"""
import collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from std import pidata


def report(ans, keys, md=True):
    low = ans.lower(); rep = {}
    if md: low = re.sub(r"[*`]", "", low)
    for k in keys:
        kk = re.escape(k.lower()); pat = kk + r"(?: is|:) " + (r"|\|[ \t]*" + kk + r"[ \t]*\|[ \t]*" if md else "")
        hits = [m.end() for m in re.finditer(pat, low)]
        if hits: rep[k] = re.split(r"[,;.\n|(]" if md else r"[,;.\n]", low[hits[-1]:])[0].strip().strip("'\"")
    return rep


def score(ans, s, md=True):
    rep = report(ans, s["keys"], md); n = len(s["keys"]); g = {k: v.lower() for k, v in s["gold"].items()}
    ok = sum(rep.get(k) == g[k] for k in s["keys"]); old = sum(k in rep and rep[k] != g[k] and rep[k] in [x.lower() for x in s["hist"][k][:-1]] for k in s["keys"])
    return dict(acc=ok / n, old=old / n, miss=1 - len(rep) / n, none=float(not rep))


if __name__ == "__main__":
    R = collections.defaultdict(dict)
    for f in sys.argv[1:]:
        for r in json.load(open(f))["rows"]:
            s = pidata.stream(46, r["U"], r["seed"]); t = score(r["ans"], s); R[r["arm"]][(r["seed"], r["U"])] = (r["acc"], score(r["ans"], s, False)["acc"], t["acc"], t["old"], t["miss"], t["none"])
    rng = np.random.default_rng(0)
    for arm in R:
        v = np.array(list(R[arm].values())); print(f"{arm:36s} n={len(v)} strict {v[:,0].mean():.3f} lenient {v[:,1].mean():.3f} markdown {v[:,2].mean():.3f} | stale {v[:,3].mean():.3f} missing {v[:,4].mean():.3f} no key named {v[:,5].mean():.2f}")
        if arm != "base" and "base" in R:
            ks = sorted(set(R[arm]) & set(R["base"])); d = np.array([R[arm][k][2] - R["base"][k][2] for k in ks]); b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            print(f"    - base (markdown): {d.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}]")

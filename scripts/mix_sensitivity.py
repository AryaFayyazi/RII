"""POST-HOC sensitivity of the FC-Mix break-even share to the shape of the curve (external review of 2026-12-22, W3). No model runs.
Per-context gains as scripts/mix_analyze.py (4 contexts at each of 5 levels; pooled = mean of the four models per context). Break-even = first p at which the curve
reaches 0 from below, by (a) the registered least-squares line, (b) straight lines between the level means, (c) straight lines between the level means after
monotone (pool-adjacent-violators) regression. R2 of (a) on contexts and on level means; F test of lack of fit. Bootstrap: contexts within levels, B = 10,000, seed 0.
Usage: python scripts/mix_sensitivity.py RESULTS_DIR [OUT.json]"""
import json, os, random, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mix_analyze import per_context
R = sys.argv[1]; B = 10000; P = np.array([0, .25, .5, .75, 1.])


def pav(y):
    b = [[v, 1] for v in y]; i = 0
    while i < len(b) - 1:
        if b[i][0] > b[i + 1][0] + 1e-15: n = b[i][1] + b[i + 1][1]; b[i] = [(b[i][0] * b[i][1] + b[i + 1][0] * b[i + 1][1]) / n, n]; del b[i + 1]; i = max(i - 1, 0)
        else: i += 1
    return np.array([v for v, n in b for _ in range(n)])


def cross(y):
    if y[0] >= 0: return 0.0
    for i in range(4):
        if y[i + 1] >= 0: return float(P[i] + .25 * -y[i] / (y[i + 1] - y[i]))
    return 1.0                                                  # never reaches 0: censored at 1


def line(G): x = np.repeat(P, G.shape[1]); s, a = np.polyfit(x, G.ravel(), 1); return float(-a / s), a, s


per = {t: per_context(f"{R}/RV_mix_{t}.json") for t in ("q7", "q14", "m7", "l8")}; out = {}
def grid(c): return np.array([[c[i]["all"][1] - c[i]["all"][0] for i in sorted(c) if abs(c[i]["p"] - p) < 1e-9] for p in P])
G_ = {t: grid(c) for t, c in per.items()}; G_["pooled"] = sum(G_.values()) / 4
for t, G in G_.items():
    assert G.shape == (5, 4); mu = G.mean(1); ps, a, s = line(G); fit = a + s * P
    sse = ((G - fit[:, None]) ** 2).sum(); pe = ((G - mu[:, None]) ** 2).sum(); F = ((sse - pe) / 3) / (pe / 15); rng = np.random.default_rng(0)
    bs = [[], [], []]
    for _ in range(B):
        g = np.stack([r[rng.integers(0, 4, 4)] for r in G]); m = g.mean(1); bs[0].append(line(g)[0]); bs[1].append(cross(m)); bs[2].append(cross(pav(m)))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    o = out[t] = dict(means=mu.tolist(), line=[ps, *q(bs[0])], piecewise=[cross(mu), *q(bs[1])], monotone=[cross(pav(mu)), *q(bs[2])], r2_contexts=float(1 - sse / ((G - G.mean()) ** 2).sum()),
                      r2_means=float(1 - ((mu - fit) ** 2).sum() / ((mu - mu.mean()) ** 2).sum()), lack_of_fit_F=float(F), lack_of_fit_p=float(stats.f.sf(F, 3, 15)))
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    print(f"{t:7s} means {np.round(mu, 3).tolist()}  line {f(o['line'])}  between levels {f(o['piecewise'])}  monotone {f(o['monotone'])}  R2 contexts {o['r2_contexts']:.3f} means {o['r2_means']:.3f}  lack of fit F(3,15)={F:.2f} p={o['lack_of_fit_p']:.3f}")
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"), indent=1)

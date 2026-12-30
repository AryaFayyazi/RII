"""Post hoc, after PREREG MA: what separates the models in which RII fails? Usage: ma_post.py OUT.json TAG=PI_GAIN:FILE ... (same arguments as ma_analyze.py)"""
import json, os, sys
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ma_analyze import table, col, boot, REC
FAIL = ("oss20", "q38", "gm4"); out = {}; rng = np.random.default_rng(0); T = {}; g = {}
for s in sys.argv[2:]:
    t, r = s.split("=", 1); x, f = r.split(":", 1); T[t] = table(torch.load(f, weights_only=False)["rows"], REC); g[t] = float(x)
for t, r in T.items():
    b, o = col(r, "base") > 0, col(r, "ok") > 0; f = lambda z: (col(z, "LOp") > 0).mean(); ci = np.percentile(boot(r, f, rng), [2.5, 97.5])
    out[t] = dict(pred=f(r), pred_ci=ci.tolist(), meas=(col(r, "LO1") > 0).mean(), meas_ci=np.percentile(boot(r, lambda z: (col(z, "LO1") > 0).mean(), rng), [2.5, 97.5]).tolist(), gain=g[t], above=col(r, "above").mean(),
                  imed=float(np.median(col(r, "Imed"))), eps=float(np.median(col(r, "eps"))), margin=float(-np.median(col(r, "LO0"))), right=int(b.sum()), lost=int((b & ~o).sum()), wrong=int((~b).sum()), fixed=int((~b & o).sum()))
    e = out[t]; print(f"{t:7s}{'*' if t in FAIL else ' '} predicted {e['pred']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] measured {e['meas']:.3f} | median trace stale {e['imed']:.3f} latest {e['eps']:.3f}, stale above {e['above']:.2f} | margin {e['margin']:.1f} | right {e['right']} lost {e['lost']} | wrong {e['wrong']} fixed {e['fixed']} | PI gain {g[t]:+.3f}")
k = list(T); y = [g[t] for t in k]; keep = [t for t in k if t not in FAIL]
for n, ks in (("14 models", k), ("11 models that pass the check", keep)):
    for q in ("pred", "above", "margin"): s = spearmanr([out[t][q] for t in ks], [g[t] for t in ks]); print(n, q, "Spearman with PI gain %.2f (p %.3f)" % (s.statistic, s.pvalue))
r = np.array([spearmanr([out[t]["pred"] for t in k if t != z], [g[t] for t in k if t != z]).statistic for z in k]); print("leave one model out: Spearman %.2f to %.2f" % (r.min(), r.max()))
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)

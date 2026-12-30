"""Analysis of the margin experiment (PREREGISTRATION MA in docs/rii.md), fixed before the data.
Per question (keys whose latest and stale values start with the same token are left out, as in PREREG Q), over the inhibited heads:
  LO0  log( attention on the latest value / attention on all stale values ), no inhibition         margin to overcome = -LO0
  LOp  the same after subtracting beta * trace from the same logits (fixed-logit prediction, Proposition 2)
  LO1  the same as measured in the inhibited model
Intervals: 95% bootstrap over streams (4,000 draws). Usage: ma_analyze.py OUT.json TAG=PI_GAIN:FILE ..."""
import json, sys
import numpy as np, torch
from scipy.stats import spearmanr, rankdata
EPS = 1e-30; B = 4000; REC = "K16B80"


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool); n1, n0 = y.sum(), (~y).sum()
    return float("nan") if n1 == 0 or n0 == 0 else (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def lo(a, l): return float(np.log(a[:, l].sum() + EPS) - np.log(a[:, ~l].sum() + EPS))


def table(rows, arm):
    out = []
    for r in rows:
        if r["ambiguous"] or arm not in r: continue
        q = r[arm]; l = r["occ"] == r["occ"].max(); I = q["I"].astype(float); w = q["a0"][:, ~l].sum(0) + EPS
        out.append(dict(seed=r["seed"], LO0=lo(q["a0"], l), LOp=lo(q["pred"], l), LO1=lo(q["a1"], l), base=bool(r["base"]["ok"]), ok=bool(q["ok"]),
                        dlp=(q["lp_lat"] - q["lp_stale"]) - (r["base"]["lp_lat"] - r["base"]["lp_stale"]),
                        eps=float(I[l].max()), gamma=float(I[~l].min()), Imed=float(np.median(I[~l])), Iw=float((I[~l] * w).sum() / w.sum()),
                        above=float((I[~l] > I[l].max()).mean())))
    return out


def col(t, k): return np.array([x[k] for x in t], float)


def summary(t):
    b, o = col(t, "base") > 0, col(t, "ok") > 0; p = col(t, "LOp")
    return dict(n=len(t), base=b.mean(), rii=o.mean(), order_base=(col(t, "LO0") > 0).mean(), order_pred=(p > 0).mean(), order_rii=(col(t, "LO1") > 0).mean(),
                sign_agree=((p > 0) == (col(t, "LO1") > 0)).mean(), r_logodds=float(np.corrcoef(p, col(t, "LO1"))[0, 1]), n_wrong=int((~b).sum()), n_right=int(b.sum()),
                auc_fix=auroc(p[~b], o[~b]), auc_fix_margin=auroc(col(t, "LO0")[~b], o[~b]), auc_fix_shift=auroc((p - col(t, "LO0"))[~b], o[~b]), auc_keep=auroc(p[b], o[b]),
                rho_dlp=float(spearmanr(p - col(t, "LO0"), col(t, "dlp")).statistic), margin=-np.median(col(t, "LO0")), shift=np.median(p - col(t, "LO0")),
                diff=np.percentile(col(t, "Imed") - col(t, "eps"), [5, 25, 50, 75, 95]).tolist(), diff_w=np.percentile(col(t, "Iw") - col(t, "eps"), [5, 25, 50, 75, 95]).tolist(),
                gamma_eps=np.percentile(col(t, "gamma") - col(t, "eps"), [5, 25, 50, 75, 95]).tolist(), above=col(t, "above").mean(), eps=np.percentile(col(t, "eps"), [50, 95]).tolist())


def boot(t, f, rng):
    S = sorted({x["seed"] for x in t}); by = {s: [x for x in t if x["seed"] == s] for s in S}
    return np.array([f([x for i in rng.integers(0, len(S), len(S)) for x in by[S[i]]]) for _ in range(B)])


if __name__ == "__main__":
    out = {"models": {}, "arms": {}}; T = {}; gain = {}; rng = np.random.default_rng(0)
    for spec in sys.argv[2:]:
        tag, rest = spec.split("=", 1); g, f = rest.split(":", 1); gain[tag] = float(g); rows = torch.load(f, weights_only=False)["rows"]
        T[tag] = table(rows, REC); out["models"][tag] = summary(T[tag]) | dict(pi_gain=float(g))
        for arm in [k for k in rows[0] if k.startswith("K")]: out["arms"][f"{tag}/{arm}"] = summary(table(rows, arm))
    tags = list(T)
    for k in tags:
        s = out["models"][k]; print(f"{k:7s} n={s['n']} base {s['base']:.3f} rii {s['rii']:.3f} | order base {s['order_base']:.3f} predicted {s['order_pred']:.3f} measured {s['order_rii']:.3f} agree {s['sign_agree']:.3f} r {s['r_logodds']:.2f}"
                                    f" | AUROC fix {s['auc_fix']:.2f} (margin alone {s['auc_fix_margin']:.2f}) keep {s['auc_keep']:.2f} | margin {s['margin']:.1f} shift {s['shift']:.1f} nats | trace diff med {s['diff'][2]:.3f} stale above latest {s['above']:.2f}")
    f1 = lambda t: ((col(t, "LOp") > 0) == (col(t, "LO1") > 0)).mean()
    b1 = np.mean([boot(T[k], f1, rng) for k in tags], 0); out["MA1"] = [float(np.mean([f1(T[k]) for k in tags])), *np.percentile(b1, [2.5, 97.5]).tolist()]

    def fixauc(t, key="LOp"): w = [x for x in t if not x["base"]]; return auroc(col(w, key), col(w, "ok") > 0) if w else float("nan")
    use = [k for k in tags if sum((not x["base"]) and x["ok"] for x in T[k]) >= 10 and sum((not x["base"]) and not x["ok"] for x in T[k]) >= 10]; out["MA2_models"] = use
    if use:
        B2 = np.nanmean([boot(T[k], lambda t: fixauc(t), rng) for k in use], 0); out["MA2"] = [float(np.mean([fixauc(T[k]) for k in use])), *np.percentile(B2, [2.5, 97.5]).tolist()]
        B3 = np.nanmean([boot(T[k], lambda t: fixauc(t) - fixauc(t, "LO0"), rng) for k in use], 0); out["MA2_minus_margin_alone"] = [float(np.mean([fixauc(T[k]) - fixauc(T[k], "LO0") for k in use])), *np.percentile(B3, [2.5, 97.5]).tolist()]
    if len(tags) >= 5:
        x = [out["models"][k]["order_pred"] - out["models"][k]["order_base"] for k in tags]; y = [out["models"][k]["rii"] - out["models"][k]["base"] for k in tags]
        for name, z in (("MA3_pi_gain", [gain[k] for k in tags]), ("next_token_gain", y)):
            s = spearmanr(x, z); out[name] = [float(s.statistic), float(s.pvalue)]
    for k in ("MA1", "MA2_models", "MA2", "MA2_minus_margin_alone", "MA3_pi_gain", "next_token_gain"): print(k, out.get(k))
    for k, s in out["arms"].items():
        if not k.endswith("/" + REC): print(f"{k:14s} base {s['base']:.3f} rii {s['rii']:.3f} order predicted {s['order_pred']:.3f} measured {s['order_rii']:.3f}")
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)

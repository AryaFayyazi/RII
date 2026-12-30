"""Baselines for the prediction of the margin experiment (post hoc, plan "MB" in docs/rii.md). Target: which of latest / stale values gets more
attention in the inhibited heads under RII. Usage: ma_baselines.py OUT.json TAG=FILE ..."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ma_analyze import auroc, lo, EPS, REC
B = 4000; BETA = float(REC.split("B")[1]); NAMES = ["latest", "majority", "att", "trace", "att_fit", "trace_fit", "pred"]


def load(f):
    r = [x for x in torch.load(f, weights_only=False)["rows"] if not x["ambiguous"] and REC in x]; out = {k: [] for k in ("seed", "LO0", "LOp", "LO1", "TR", "base", "ok")}
    for x in r:
        q = x[REC]; l = x["occ"] == x["occ"].max(); w = np.exp(-BETA * q["I"].astype(float))
        for k, v in dict(seed=x["seed"], LO0=lo(q["a0"], l), LOp=lo(q["pred"], l), LO1=lo(q["a1"], l), TR=np.log(w[l].sum() + EPS) - np.log(w[~l].sum() + EPS), base=x["base"]["ok"], ok=q["ok"]).items(): out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def cut(s, y):      # threshold with the best accuracy on the training streams
    c = np.unique(s); c = np.r_[c[0] - 1, (c[1:] + c[:-1]) / 2, c[-1] + 1]; o = np.sort(s[y]); n = np.sort(s[~y])
    return c[np.argmax(len(o) - np.searchsorted(o, c, "right") + np.searchsorted(n, c, "right"))]


def guesses(d):
    y = d["LO1"] > 0; g = dict(latest=np.ones(len(y), bool), majority=np.full(len(y), y.mean() >= .5), att=d["LO0"] > 0, trace=d["TR"] > 0, pred=d["LOp"] > 0)
    for n, k in (("att_fit", "LO0"), ("trace_fit", "TR")):
        g[n] = np.zeros(len(y), bool)
        for s in np.unique(d["seed"]): te = d["seed"] == s; g[n][te] = d[k][te] > cut(d[k][~te], y[~te])
    return g, y


def acc(g, y, w): return (w * (g == y)).sum() / w.sum()
def bal(g, y, w): return .5 * ((w * (g & y)).sum() / (w * y).sum() + (w * (~g & ~y)).sum() / (w * ~y).sum())


if __name__ == "__main__":
    rng = np.random.default_rng(0); D = {t: load(f) for t, f in (s.split("=", 1) for s in sys.argv[2:])}; out = dict(models={}, mean={}); BS = {m: {n: [] for n in NAMES} for m in ("acc", "bal")}; AU = {k: [] for k in ("LO0", "TR", "LOp")}
    for t, d in D.items():
        g, y = guesses(d); one = np.ones(len(y)); ch = (d["LO0"] > 0) != y; p, e = g["pred"], d["base"].astype(bool); fx = ~e & d["ok"].astype(bool); no = ~e & ~d["ok"].astype(bool); shift = d["LO1"] - d["LO0"]
        o = out["models"][t] = dict(n=len(y), latest_leads=y.mean(), acc={n: acc(g[n], y, one) for n in NAMES}, bal={n: bal(g[n], y, one) for n in NAMES}, auroc={k: auroc(d[k], y) for k in AU},
            confusion=dict(tp=int((p & y).sum()), fn=int((~p & y).sum()), fp=int((p & ~y).sum()), tn=int((~p & ~y).sum())), n_changed=int(ch.sum()), acc_changed=(p == y)[ch].mean(), acc_unchanged=(p == y)[~ch].mean(),
            to_latest=int((ch & y).sum()), to_stale=int((ch & ~y).sum()), mae=dict(pred=np.median(abs(d["LOp"] - d["LO1"])), att=np.median(abs(d["LO0"] - d["LO1"])), att_shift=np.median(abs(d["LO0"] + shift.mean() - d["LO1"]))), bias=np.median(d["LOp"] - d["LO1"]),
            fixed=int(fx.sum()), fixed_latest_leads=int((fx & y).sum()), unfixed=int(no.sum()), unfixed_latest_leads=int((no & y).sum()))
        S = np.unique(d["seed"]); W = np.stack([np.bincount(rng.integers(0, len(S), len(S)), minlength=len(S)) for _ in range(B)])[:, np.searchsorted(S, d["seed"])].astype(float)
        for n in NAMES:
            c = g[n] == y; BS["acc"][n].append((W * c).sum(1) / W.sum(1)); BS["bal"][n].append(.5 * ((W * (c & y)).sum(1) / (W * y).sum(1) + (W * (c & ~y)).sum(1) / (W * ~y).sum(1)))
        print(f"{t:7s} n {o['n']} latest leads {o['latest_leads']:.3f} | acc " + " ".join(f"{n} {o['acc'][n]:.3f}" for n in NAMES) + " | bal " + " ".join(f"{n} {o['bal'][n]:.3f}" for n in NAMES[2:]) + " | AUROC " + " ".join(f"{k} {v:.3f}" for k, v in o["auroc"].items()))
        print(f"        confusion {o['confusion']} | changed {o['n_changed']} (to latest {o['to_latest']}, to stale {o['to_stale']}) acc {o['acc_changed']:.3f}, unchanged acc {o['acc_unchanged']:.3f} | MAE {o['mae']} bias {o['bias']:.2f} | corrected {fx.sum()} latest leads {(fx & y).sum()}; not corrected {no.sum()} leads {(no & y).sum()}")
    ci = lambda x: np.nanpercentile(x, [2.5, 97.5]).tolist(); M = list(out["models"].values())
    for m in ("acc", "bal"):
        b = {n: np.mean(BS[m][n], 0) for n in NAMES}; mu = {n: float(np.mean([o[m][n] for o in M])) for n in NAMES}
        out["mean"][m] = {n: [mu[n], *ci(b[n])] for n in NAMES}; out["mean"][m + "_pred_minus"] = {n: [mu["pred"] - mu[n], *ci(b["pred"] - b[n])] for n in NAMES[:-1]}
    out["mean"]["auroc"] = {k: float(np.mean([o["auroc"][k] for o in M])) for k in AU}
    for k in ("acc_changed", "acc_unchanged", "bias"): out["mean"][k] = float(np.mean([o[k] for o in M]))
    out["mean"]["mae"] = {k: float(np.mean([o["mae"][k] for o in M])) for k in M[0]["mae"]}
    for k in ("n", "n_changed", "to_latest", "to_stale", "fixed", "fixed_latest_leads", "unfixed", "unfixed_latest_leads"): out["mean"][k] = int(sum(o[k] for o in M))
    out["mean"]["pred_best_in"] = {m: int(sum(o[m]["pred"] >= max(o[m][n] for n in NAMES[:-1]) for o in M)) for m in ("acc", "bal")}
    print(json.dumps(out["mean"], indent=1)); json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)

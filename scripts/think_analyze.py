"""Analysis of scripts/think_run.py (docs/rii.md, PREREG W). Contexts are resampled within model (B = 10,000, seed 0).
(1) accuracy by thinking budget, base / late / all; (2) conflict signals: AUROC changed against unchanged; (3) thinking on demand: think only where the
signal exceeds a threshold, answer directly with RII elsewhere. Curves are reweighted to a share `mix` of changed questions, because FC-Fresh has far more
of them than ordinary use; thresholds run over all values. Usage: think_analyze.py FILE [--B 10000] [--json OUT]"""
import argparse, json, random
from collections import defaultdict
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--B", type=int, default=10000); ap.add_argument("--json"); a = ap.parse_args()
Z = [r for r in json.load(open(a.file))["rows"]]; ctx = sorted({r["ctx"] for r in Z}); by = {c: [r for r in Z if r["ctx"] == c] for c in ctx}; out = {}
rng = np.random.default_rng(0); IDX = rng.integers(0, len(ctx), (a.B, len(ctx)))
def ci(f, sel=lambda r: True):
    """mean of f over the selected questions, contexts resampled"""
    s = np.array([[sum(f(r) for r in by[c] if sel(r)), sum(1 for r in by[c] if sel(r))] for c in ctx], float); b = s[IDX].sum(1); b = b[:, 0] / np.maximum(b[:, 1], 1)
    return s[:, 0].sum() / s[:, 1].sum(), np.quantile(b, .025), np.quantile(b, .975)
F = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"; BK = list(Z[0]["budget"]); has_all = "all" in Z[0]
print(len(Z), "questions,", len(ctx), "contexts; thinking tokens: mean", round(np.mean([r["ntok"] for r in Z])), "median", np.median([r["ntok"] for r in Z]), "unfinished", sum(not r["fin"] for r in Z))
for k in ("changed", "unchanged", "re-mentioned"):
    sel = lambda r: r["kind"] == k
    if not any(map(sel, Z)): continue
    print(f"\n== {k} (n = {sum(map(sel, Z))})\nbudget      base    late    late - base" + ("                  all - base" if has_all else ""))
    for b in ["0"] + BK:
        g = (lambda r, w: r["direct"][w]["ok"]) if b == "0" else (lambda r, w: r["budget"][b][w]["ok"]); w = "U" if b == "0" else "late"
        d = ci(lambda r: g(r, w) - g(r, "base"), sel); out[f"{k}|{b}"] = dict(base=ci(lambda r: g(r, "base"), sel)[0], late=ci(lambda r: g(r, w), sel)[0], diff=d)
        line = f"{b:>6s}   {out[f'{k}|{b}']['base']:.3f}   {out[f'{k}|{b}']['late']:.3f}   {F(d)}"
        if has_all and b != "0": e = ci(lambda r: r["all"][b]["ok"] - r["budget"][b]["base"]["ok"], sel); out[f"{k}|{b}"]["all"] = e; line += f"   {F(e)}"
        print(line)
# PREREGISTRATION W: W1 late - base averaged over budgets 32, 64, 128 (changed), W2 / W3 late - base at full thinking (changed / unchanged)
ld = lambda r, b: r["budget"][b]["late"]["ok"] - r["budget"][b]["base"]["ok"]; kd = lambda k: (lambda r: r["kind"] == k)
W = {"W1 changed, mean of budgets 32, 64, 128 (lo > 0)": (ci(lambda r: sum(ld(r, b) for b in ("32", "64", "128")) / 3, kd("changed")), 0.0),
     "W2 changed, full thinking (lo > -0.03)": (ci(lambda r: ld(r, "full"), kd("changed")), -.03), "W3 unchanged, full thinking (lo > -0.03)": (ci(lambda r: ld(r, "full"), kd("unchanged")), -.03)}
print("\n== tests of PREREGISTRATION W" + ("" if len(ctx) == 9 else "  (dev or incomplete data: not a test)"))
for n, (x, bar) in W.items(): print(f"{n:52s} {F(x)}  {'PASS' if x[1] > bar else 'FAIL'}"); out[n[:2]] = x
SIG = {"v_max": lambda r: r["sig"]["v_max"], "v_mean": lambda r: r["sig"]["v_mean"], "p_max": lambda r: r["sig"]["p_max"], "repeats": lambda r: r["sig"]["rep"],
       "1 - p(first)": lambda r: 1 - r["conf"]["p1"], "1 - margin": lambda r: 1 - r["conf"]["margin"], "entropy": lambda r: r["conf"]["ent"], "-logp(answer)": lambda r: -r["conf"]["ans"],
       "answers differ": lambda r: float(r["direct"]["base"]["pred"].lower() != r["direct"]["U"]["pred"].lower())}
def auroc(x, y, wx=None, wy=None):
    x, y = np.asarray(x, float), np.asarray(y, float); return float(((x[:, None] > y[None]) + .5 * (x[:, None] == y[None])).mean())
print("\n== conflict signals: AUROC, changed against unchanged")
for n, f in SIG.items():
    X = {c: ([f(r) for r in by[c] if r["kind"] == "changed"], [f(r) for r in by[c] if r["kind"] == "unchanged"]) for c in ctx}
    p = lambda cs: auroc(sum((X[c][0] for c in cs), []), sum((X[c][1] for c in cs), [])); bs = [p([ctx[j] for j in IDX[b]]) for b in range(min(a.B, 1000))]
    out["auroc|" + n] = (p(ctx), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))); print(f"{n:16s} {out['auroc|' + n][0]:.3f} [{out['auroc|' + n][1]:.3f}, {out['auroc|' + n][2]:.3f}]")
Q = [r for r in Z if r["kind"] != "re-mentioned"]; ch = np.array([r["kind"] == "changed" for r in Q]); tk = np.array([r["ntok"] for r in Q], float)
hi = np.array([r["budget"]["full"]["base"]["ok"] for r in Q], float)
print("\n== thinking on demand: share of the always-think tokens needed to come within 0.01 / 0.02 of always-think accuracy (lower is better), and area under the accuracy curve over the share thinking")
for low_name in ("U", "base"):
    lo = np.array([r["direct"][low_name]["ok"] for r in Q], float)
    for mix in (.1, .25, .5):
        w = np.where(ch, mix / ch.sum(), (1 - mix) / (~ch).sum()); top = (w * hi).sum(); tt = (w * tk).sum(); row = []
        for n, f in list(SIG.items()) + [("random", None), ("oracle", None)]:
            s = rng.random(len(Q)) if n == "random" else ch.astype(float) if n == "oracle" else np.array([f(r) for r in Q]); pts = [(0., (w * lo).sum(), 0.)]
            for t in np.unique(s)[::-1]: k = s >= t; pts.append(((w * tk * k).sum() / tt, (w * np.where(k, hi, lo)).sum(), (w * k).sum()))
            if n == "random": pts = [(x, x * top + (1 - x) * (w * lo).sum(), x) for x in np.linspace(0, 1, 201)]
            need = [min([p[0] for p in pts if p[1] >= top - e] or [1.]) for e in (.01, .02)]; q = sorted((p[2], p[1]) for p in pts); au = float(np.trapezoid([y for _, y in q], [x for x, _ in q]))
            out[f"route|{low_name}|{mix}|{n}"] = dict(always=float(top), direct=float((w * lo).sum()), need01=need[0], need02=need[1], area=au); row.append(f"{n}: {need[0]:.2f}/{need[1]:.2f}/{au:.3f}")
        print(f"elsewhere direct {low_name:4s} changed share {mix}: always think {top:.3f}, never {(w * lo).sum():.3f} | " + "  ".join(row))
if a.json: json.dump(out, open(a.json, "w"), indent=1)

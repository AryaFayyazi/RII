"""Primary tests of one new model (PREREGISTRATIONS S and NW) and its row of the main table, from PREFIX_{ff,pi,hot}_TAG.json.
Paired differences RII - base; percentile bootstrap (B = 10,000, seed 0); FC-Fresh resamples contexts (ratio of sums), PI-LLM streams, HotpotQA questions:
the same estimators as ff_analyze.py and rii_harm_analyze.py. Also checks that the runs are complete.
Usage: python scripts/newfam_row.py RESULTS_DIR PREFIX TAG NAME [--pi pf]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("res", "prefix", "tag", "name")]; ap.add_argument("--pi", default="pi", help="pi: standard reply; pf: reply started for every arm"); a = ap.parse_args()
U, B = "g:ci30d4+frz+csk4:80:src:q", 10000
load = lambda k: json.load(open(f"{a.res}/{a.prefix}_{k}_{a.tag}.json"))["rows"]


def ci(d, n=None):
    """d, n: sums and counts per cluster."""
    d = np.asarray(d, float); n = np.ones(len(d)) if n is None else np.asarray(n, float); i = np.random.default_rng(0).integers(0, len(d), (B, len(d)))
    b = d[i].sum(1) / n[i].sum(1); return d.sum() / n.sum(), *np.quantile(b, [.025, .975])


def tex(x, lo, hi):
    f = lambda v: f"{v:+.3f}".replace("0.", ".", 1); m = "up" if lo > 0 else "down" if hi < 0 else "nsig"; g = lambda v: f"{v:.3f}".replace("0.", ".", 1)
    return f"\\{m}{{{f(x)}}} \\ci{{{g(lo)}}}{{{g(hi)}}}"


num = lambda v: f"{v:.3f}".replace("0.", ".", 1); out = {}
F = {arm: {(r["ctx"], r["i"]): r for r in load("ff") if r["arm"] == arm} for arm in ("base", U)}; assert F["base"].keys() == F[U].keys()
KIND = {"changed": (711, lambda r: r["conflict"] and not r.get("rm")), "unchanged": (189, lambda r: not r["conflict"] and not r.get("rm")), "re-mentioned": (47, lambda r: bool(r.get("rm")))}
for k, (n, f) in KIND.items():
    q = [x for x, r in F["base"].items() if f(r)]; assert len(q) == n, (k, len(q)); cs = sorted({c for c, _ in q}); assert k != "changed" or len(cs) == 9
    acc = [np.mean([F[arm][x]["ok"] for x in q]) for arm in ("base", U)]; d = [sum(F[U][x]["ok"] - F["base"][x]["ok"] for x in q if x[0] == c) for c in cs]
    out[k] = (*acc, *ci(d, [sum(x[0] == c for x in q) for c in cs])); out[k + " contexts better/worse"] = (sum(v > 0 for v in d), sum(v < 0 for v in d))
P = {arm: {r["seed"]: r for r in load(a.pi) if r["arm"] == arm} for arm in ("base", U)}; seeds = sorted(P["base"]); assert seeds == sorted(P[U]) == list(range(500, 510)), seeds
out["PI-LLM"] = (*[np.mean([P[arm][s]["acc"] for s in seeds]) for arm in ("base", U)], *ci([P[U][s]["acc"] - P["base"][s]["acc"] for s in seeds]))
H = load("hot"); assert len(H) == len({r["id"] for r in H}) == 1000, len(H)
for k, m in (("HotpotQA EM", "ok"), ("HotpotQA F1", "f1")): out[k] = (*[np.mean([float(r[arm][m]) for r in H]) for arm in ("base", U)], *ci([float(r[U][m]) - float(r["base"][m]) for r in H]))
for k, v in out.items(): print(f"{k:32s}", "  ".join(f"{x:+.3f}" if i > 1 else f"{x:.3f}" for i, x in enumerate(v)) if len(v) == 5 else v)
c, p, h = out["changed"], out["PI-LLM"], out["HotpotQA EM"]
print("primary:", {"changed > 0": bool(c[3] > 0), "PI-LLM > 0": bool(p[3] > 0), "HotpotQA > -0.05": bool(h[3] > -.05)})
bold = lambda x, on: f"\\textbf{{{num(x)}}}" if on else num(x); b = lambda v: f"{bold(v[0], v[4] < 0)} & {bold(v[1], v[3] > 0)}"
print(f"{a.name} & {b(c)} & {tex(*c[2:])} & {b(p)} & {tex(*p[2:])}$^a$ & {tex(*h[2:])} \\\\")

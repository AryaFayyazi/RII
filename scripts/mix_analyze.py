"""PREREGISTRATION RV-A (docs/rii.md): analysis of FC-Mix. Paired differences RII - base; percentile bootstrap, B = 10,000, seed 0, contexts
resampled within each update rate p (4 test contexts per p).
Per model and p: accuracy of base and RII on all 72 questions of a context, on changed and on kept attributes, and their differences.
Break-even rate p*: least-squares line through the 20 per-context gains (all questions) against p; p* = -intercept / slope. Its interval
comes from the same stratified bootstrap; replicates with slope <= 0 have no p* and are counted (reported share).
Pooled: the per-context gains averaged over models, then the same analysis.
Usage: python scripts/mix_analyze.py OUT.json TAG=FILE.json [TAG=FILE.json ...]   (each FILE from scripts/fcfresh_run.py, arms base and one RII arm)"""
import json, random, sys
from collections import defaultdict
B = 10000
DATA = "/path/to/data/upd/fcmix/fcmix_v1.json"


def per_context(f):
    d = json.load(open(f)); arms = sorted({r["arm"] for r in d["rows"]}); u = [a for a in arms if a != "base"]; assert len(u) == 1, arms
    meta = {c["id"]: c for c in json.load(open(DATA))["contexts"] if c["split"] == "test"}
    by = defaultdict(dict)
    for r in d["rows"]: by[(r["ctx"], r["i"])][r["arm"]] = r
    out = {}
    for cid, c in meta.items():
        q = [(cid, i) for i in range(len(c["qs"]))]; assert all(k in by and "base" in by[k] and u[0] in by[k] for k in q), (f, cid)
        e = {}
        for cat in ("all", "changed", "kept"):
            s = [k for k in q if cat == "all" or c["qs"][k[1]]["cat"] == cat]
            e[cat] = (sum(by[k]["base"]["ok"] for k in s) / len(s), sum(by[k][u[0]]["ok"] for k in s) / len(s), len(s)) if s else None
        out[cid] = dict(p=c["p"], **e)
    return out


def fit(pts):
    n = len(pts); mp = sum(p for p, _ in pts) / n; mg = sum(g for _, g in pts) / n
    sxx = sum((p - mp) ** 2 for p, _ in pts); b = sum((p - mp) * (g - mg) for p, g in pts) / sxx; a = mg - b * mp
    return a, b, (-a / b if b > 0 else None)


def analyse(ctx):
    """ctx: {cid: dict(p, all=(base, rii, n), changed=..., kept=...)} -> estimates with intervals."""
    lev = defaultdict(list)
    for cid, e in ctx.items(): lev[e["p"]].append(cid)
    rng = random.Random(0); res = {}
    def gains(ids, cat): return [ctx[i][cat][1] - ctx[i][cat][0] for i in ids if ctx[i][cat] is not None]
    for p, ids in sorted(lev.items()):
        r = res[str(p)] = {}
        for cat in ("all", "changed", "kept"):
            g = gains(ids, cat)
            if not g: continue
            bs = sorted(sum(x) / len(x) for x in ([g[rng.randrange(len(g))] for _ in g] for _ in range(B)))
            r[cat] = dict(base=sum(ctx[i][cat][0] for i in ids if ctx[i][cat]) / len(g), rii=sum(ctx[i][cat][1] for i in ids if ctx[i][cat]) / len(g),
                          diff=sum(g) / len(g), lo=bs[int(.025 * B)], hi=bs[int(.975 * B) - 1])
    pts = [(ctx[i]["p"], ctx[i]["all"][1] - ctx[i]["all"][0]) for i in ctx]; a, b, ps = fit(pts); reps, none = [], 0
    for _ in range(B):
        s = [(ctx[i]["p"], ctx[i]["all"][1] - ctx[i]["all"][0]) for p, ids in lev.items() for i in (ids[rng.randrange(len(ids))] for _ in ids)]
        x = fit(s)[2]
        if x is None: none += 1
        else: reps.append(x)
    reps.sort(); res["fit"] = dict(intercept=a, slope=b, p_star=ps, lo=reps[int(.025 * len(reps))] if reps else None,
                                   hi=reps[int(.975 * len(reps)) - 1] if reps else None, share_no_pstar=none / B)
    return res


if __name__ == "__main__":
    out, specs = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:]); allres, per = {}, {}
    for t, f in specs.items():
        per[t] = per_context(f); allres[t] = analyse(per[t])
    if len(per) > 1:                                   # pooled: mean over models of each context's numbers
        ids = sorted(set.intersection(*(set(v) for v in per.values())))
        pooled = {i: dict(p=per[next(iter(per))][i]["p"], **{c: (sum(per[t][i][c][0] for t in per) / len(per), sum(per[t][i][c][1] for t in per) / len(per), 0)
                  if all(per[t][i][c] for t in per) else None for c in ("all", "changed", "kept")}) for i in ids}
        allres["pooled"] = analyse(pooled)
    for t, r in allres.items():
        print(f"\n== {t}")
        for p in ("0.0", "0.25", "0.5", "0.75", "1.0"):
            print(f"p {p:>4}  " + "  ".join(f"{c} {r[p][c]['base']:.3f}->{r[p][c]['rii']:.3f} {r[p][c]['diff']:+.3f} [{r[p][c]['lo']:+.3f}, {r[p][c]['hi']:+.3f}]"
                                         for c in ("all", "changed", "kept") if c in r[p]))
        f = r["fit"]; print(f"break-even p* {f['p_star']} [{f['lo']}, {f['hi']}]  slope {f['slope']:+.3f}  no-p* share {f['share_no_pstar']:.3f}")
    json.dump(allres, open(out, "w"), indent=1)

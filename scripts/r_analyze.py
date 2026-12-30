"""PREREGISTRATION R (docs/rii.md): analysis of the review controls. Paired comparisons, percentile bootstrap (B = 10,000,
seed 0); PI-LLM resamples streams, FC-Fresh and FC-Sel resample contexts.
  mech  RESULTS_DIR TAG U_ARM   : R_pi_TAG.json + R_ff_TAG.json -> every arm vs base and vs U, on PI and on the three FC kinds
  sel   RESULTS_DIR DATA.json TAG:U_ARM ... : R_sel_TAG.json per model -> U - base per FC-Sel category, per model and pooled
Writes RESULTS_DIR/R_analysis_<mode>.json."""
import json, os, random, sys
from collections import defaultdict
B = 10000


def boot(cl):
    """cl: list of clusters, each a list of paired differences. Returns mean over items and the 95% interval (clusters resampled)."""
    c = [(sum(v), len(v)) for v in cl if v]; rng = random.Random(0); bs = []
    for _ in range(B):
        s = [c[rng.randrange(len(c))] for _ in c]; bs.append(sum(a for a, _ in s) / sum(n for _, n in s))
    bs.sort(); return sum(a for a, _ in c) / sum(n for _, n in c), bs[int(.025 * B)], bs[int(.975 * B) - 1]


def strat(models):
    """Pooled mean over models of per-model means; contexts resampled within each model."""
    rng = random.Random(0); est = sum(sum(sum(v) for v in cl) / sum(len(v) for v in cl) for cl in models) / len(models); bs = []
    for _ in range(B):
        t = 0
        for cl in models:
            s = [cl[rng.randrange(len(cl))] for _ in cl]; t += sum(sum(v) for v in s) / sum(len(v) for v in s)
        bs.append(t / len(models))
    bs.sort(); return est, bs[int(.025 * B)], bs[int(.975 * B) - 1]


mode, R = sys.argv[1], sys.argv[2]
out = {}
if mode == "mech":
    tag, U = sys.argv[3], sys.argv[4]
    P = json.load(open(f"{R}/R_pi_{tag}.json"))["rows"]; F = json.load(open(f"{R}/R_ff_{tag}.json"))["rows"]
    if os.path.exists(f"{R}/R_pi_{tag}_s.json"):                     # amendment R-A2: sink-protected recency, same streams and contexts
        P += json.load(open(f"{R}/R_pi_{tag}_s.json"))["rows"]; F += json.load(open(f"{R}/R_ff_{tag}_s.json"))["rows"]
    arms = sorted({r["arm"] for r in P}); assert "base" in arms and U in arms, arms
    pi = {a: {r["seed"]: r["acc"] for r in P if r["arm"] == a and r["U"] == 24} for a in arms}
    kind = lambda r: "re-mentioned" if r.get("rm") else "changed" if r["conflict"] else "unchanged"
    ff = {a: {(r["ctx"], r["i"]): r for r in F if r["arm"] == a} for a in arms}
    for a in arms:
        o = out[a] = {"pi_acc": sum(pi[a].values()) / len(pi[a])}
        for k in ("changed", "unchanged", "re-mentioned"):
            ks = [q for q, r in ff["base"].items() if kind(r) == k]; o["fc_" + k] = sum(ff[a][q]["ok"] for q in ks) / len(ks)
        for ref in ("base", U):
            if a == ref: continue
            assert set(pi[a]) == set(pi[ref]) and set(ff[a]) == set(ff[ref]), (a, ref)
            o["pi_vs_" + ref] = boot([[pi[a][s] - pi[ref][s]] for s in sorted(pi[a])])
            for k in ("changed", "unchanged", "re-mentioned"):
                cl = defaultdict(list)
                for q, r in ff[a].items():
                    if kind(r) == k: cl[q[0]].append(int(r["ok"]) - int(ff[ref][q]["ok"]))
                o[f"fc_{k}_vs_" + ref] = boot(list(cl.values()))
    for a in arms:                                                  # share of the method's gain that each arm keeps (descriptive)
        if a in ("base", U): continue
        for t, key in (("pi", "pi_acc"), ("fc", "fc_changed")):
            out[a][t + "_share_of_gain"] = (out[a][key] - out["base"][key]) / (out[U][key] - out["base"][key])
    for a in arms:
        o = out[a]; f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
        print(f"{tag} {a:40s} PI {o['pi_acc']:.3f}  FC ch {o['fc_changed']:.3f} un {o['fc_unchanged']:.3f} rm {o['fc_re-mentioned']:.3f}")
        for ref in ("base", U):
            if ("pi_vs_" + ref) in o:
                print(f"   vs {ref[:12]:12s} PI {f(o['pi_vs_' + ref])}  FC changed {f(o['fc_changed_vs_' + ref])}  unchanged "
                      f"{f(o['fc_unchanged_vs_' + ref])}  re-mentioned {f(o['fc_re-mentioned_vs_' + ref])}")
        if "pi_share_of_gain" in o: print(f"   share of RII's gain kept: PI {o['pi_share_of_gain']:.2f}  FC changed {o['fc_share_of_gain']:.2f}")
    json.dump(out, open(f"{R}/R_analysis_mech_{tag}.json", "w"), indent=1)
elif mode == "sel":
    D = json.load(open(sys.argv[3])); cat = {(c["id"], i): q["cat"] for c in D["contexts"] for i, q in enumerate(c["qs"])}
    per = {}
    for spec in sys.argv[4:]:
        tag, U = spec.split("=", 1); rows = json.load(open(f"{R}/R_sel_{tag}.json"))["rows"]
        b = {(r["ctx"], r["i"]): r for r in rows if r["arm"] == "base"}; g = {(r["ctx"], r["i"]): r for r in rows if r["arm"] == U}
        assert set(b) == set(g) and len(b) == 960, (tag, len(b), len(g))
        per[tag] = {}
        for k in ("replace", "reinforce", "add", "history"):
            cl = defaultdict(list)
            for q in b:
                if cat[q] == k: cl[q[0]].append(int(g[q]["ok"]) - int(b[q]["ok"]))
            ks = [q for q in b if cat[q] == k]
            per[tag][k] = dict(base=sum(b[q]["ok"] for q in ks) / len(ks), rii=sum(g[q]["ok"] for q in ks) / len(ks),
                               old_base=sum(b[q]["old"] for q in ks) / len(ks), old_rii=sum(g[q]["old"] for q in ks) / len(ks),
                               diff=boot(list(cl.values())), clusters=[cl[c] for c in sorted(cl)])
            d = per[tag][k]
            print(f"{tag:5s} {k:9s} base {d['base']:.3f} RII {d['rii']:.3f}  diff {d['diff'][0]:+.3f} [{d['diff'][1]:+.3f}, {d['diff'][2]:+.3f}]"
                  f"  outdated answers {d['old_base']:.3f} -> {d['old_rii']:.3f}")
    floor = {}                                                      # floor rule (PREREG R): dev base accuracy on history < 0.30
    for t in per:
        dv = json.load(open(f"{R}/R_seldev_{t}.json"))["rows"]
        hs = [r["ok"] for r in dv if r["arm"] == "base" and cat[(r["ctx"], r["i"])] == "history"]
        floor[t] = sum(hs) / len(hs); print(f"{t:5s} dev base accuracy on history questions {floor[t]:.3f}" + ("  -> below 0.30, left out of pooled history" if floor[t] < .30 else ""))
    pooled = {}
    for k in ("replace", "reinforce", "add", "history"):
        ms = [per[t][k]["clusters"] for t in per if k != "history" or floor[t] >= .30]
        pooled[k] = strat(ms) if ms else None
        print(f"pooled {k:9s} " + (f"{pooled[k][0]:+.3f} [{pooled[k][1]:+.3f}, {pooled[k][2]:+.3f}] over {len(ms)} models" if ms else "no model above the floor"))
    for t in per:
        for k in per[t]: per[t][k].pop("clusters")
    json.dump(dict(per_model=per, pooled=pooled, dev_history_base=floor), open(f"{R}/R_analysis_sel.json", "w"), indent=1)

"""PREREGISTRATION K (docs/rii.md): analysis of the head-count sweep and of the conformal choice of K. Paired differences RII - base, percentile
bootstrap (B = 10,000, seed 0): contexts resampled for FC-Fresh, questions for HotpotQA. Pooled: mean over models, contexts resampled within model.
Usage: python scripts/ksweep_analyze.py RESULTS_DIR TAG [TAG ...]   (writes RESULTS_DIR/KS_analysis.json)"""
import json, os, random, sys
from collections import defaultdict
B, KS = 10000, (1, 4, 8, 16, 32, 64, 128)
REC = dict(q7=("R_ff_q7", "I_hot_q7_0"), l8=("I_ff_l8", "T1_hot_l8"), m7=("I_ff_m7", "T1_hot_m7"), q14=("I_ff_q14", "T1_hot_q14"), q3=("L_ff_q3", "L_hot_q3fix_0"),
           oss20=("S_ff_oss20", "S_hot_oss20"), muse30=("S_ff_muse30", "S_hot_muse30"), q38=("NW_ff_q38", "NW_hot_q38"), gm4=("NW_ff_gm4", "NW_hot_gm4"))           # base and K = 16 of record
R = sys.argv[1]; tags = sys.argv[2:]; load = lambda f: json.load(open(f"{R}/{f}.json"))
U = lambda t: "g:ci30d4+frz:80:src:q" if t == "l8" else "g:ci30d4+frz+csk4:80:src:q"
kind = lambda r: "re-mentioned" if r.get("rm") else "changed" if r["conflict"] else "unchanged"


def ci(bs): bs.sort(); return bs[int(.025 * B)], bs[int(.975 * B) - 1]
def ratio(cl): return sum(sum(v) for v in cl) / sum(len(v) for v in cl)
def boot(models):
    """models: list (one per model) of clusters (lists of paired differences)."""
    rng = random.Random(0); est = sum(map(ratio, models)) / len(models)
    return (est, *ci([sum(ratio([cl[rng.randrange(len(cl))] for _ in cl]) for cl in models) / len(models) for _ in range(B)]))


out = {}; pooled = defaultdict(list); fmt = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
for t in tags:
    rec = load(REC[t][0])["rows"]; base = {(r["ctx"], r["i"]): r for r in rec if r["arm"] == "base"}; ff = {16: {(r["ctx"], r["i"]): r for r in rec if r["arm"] == U(t)}}
    hr = {r["id"]: r for r in load(REC[t][1])["rows"][:250]}; hot = {16: {i: r[U(t)] for i, r in hr.items()}}; o = out[t] = dict(k={})
    for k in KS:
        if k != 16:
            ff[k] = {(r["ctx"], r["i"]): r for r in load(f"KS_ff_{t}_{k}")["rows"]}; hot[k] = {r["id"]: r[U(t)] for r in load(f"KS_hot_{t}_{k}")["rows"]}
        assert set(ff[k]) == set(base) and all(ff[k][q]["gold"] == base[q]["gold"] for q in base), (t, k, "FC items differ")
        assert list(hot[k]) == list(hr) and len(hr) == 250, (t, k, "HotpotQA items differ")
        e = o["k"][k] = {}
        for kd in ("changed", "unchanged", "re-mentioned"):
            cl = defaultdict(list); [cl[q[0]].append(int(ff[k][q]["ok"]) - int(base[q]["ok"])) for q in sorted(base) if kind(base[q]) == kd]
            qs = [q for q in base if kind(base[q]) == kd]; e[kd] = dict(acc=sum(ff[k][q]["ok"] for q in qs) / len(qs), base=sum(base[q]["ok"] for q in qs) / len(qs), diff=boot([list(cl.values())])); pooled[(kd, k)].append(list(cl.values()))
        for m in ("ok", "f1"): d = [[hot[k][i][m] - hr[i]["base"][m]] for i in hr]; e["hot_" + m] = boot([d]); pooled[("hot_" + m, k)].append(d)
    pick = load("KL_pick_l8" if t == "l8" else f"KS_pick_{t}")   # Llama: PREREG KL replaces the invalid KS calibration
    o["pick"] = pick["result"]
    print(f"\n== {t}: base changed {e['changed']['base']:.3f}; conformal K* {pick['result']['0.05']['K']} (alpha .05, Khat {pick['result']['0.05']['Khat']}), {pick['result']['0.1']['K']} (alpha .10)")
    for k in KS:
        e = o["k"][k]; print(f"K {k:3d}  changed {e['changed']['acc']:.3f} {fmt(e['changed']['diff'])}  unchanged {fmt(e['unchanged']['diff'])}  re-mentioned {fmt(e['re-mentioned']['diff'])}  HotpotQA EM {fmt(e['hot_ok'])}")
    for al in ("0.05", "0.1"):                                        # adaptive against fixed 16 (K* = 0 means base)
        ks = pick["result"][al]["K"]; A = base if ks == 0 else ff[ks]
        for kd in ("changed", "unchanged"):
            cl = defaultdict(list); [cl[q[0]].append(int(A[q]["ok"]) - int(ff[16][q]["ok"])) for q in sorted(base) if kind(base[q]) == kd]
            o[f"adaptive_{al}_{kd}"] = boot([list(cl.values())]); pooled[(f"adaptive_{al}_{kd}", 0)].append(list(cl.values()))
        print(f"adaptive (alpha {al}, K {ks}) - fixed 16: changed {fmt(o[f'adaptive_{al}_changed'])}  unchanged {fmt(o[f'adaptive_{al}_unchanged'])}")
print(f"\n== pooled over {len(tags)} models"); out["pooled"] = {}
for (kd, k), ms in pooled.items(): out["pooled"][f"{kd}|{k}"] = v = boot(ms); print(f"{kd:24s} K {k:3d}  {fmt(v)}")
f = f"{R}/KS_cost_q7_16.json"
if "q7" in tags and os.path.exists(f):
    print("\n== cost, fast path, Qwen2.5-7B"); out["cost"] = {k: load(f"KS_cost_q7_{k}")["rows"] for k in KS}
    for k in KS: print(k, [(r.get("arm"), r.get("T"), r.get("sec"), r.get("peak_gib")) for r in out["cost"][k]])
json.dump(out, open(os.environ.get("KOUT", f"{R}/KS_analysis.json"), "w"), indent=1)

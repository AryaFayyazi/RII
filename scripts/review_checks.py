"""Usage: python scripts/review_checks.py [OUT.json]. Reviewer checks on FC-Fresh (existing test files, Table 1 models): strict scoring (correct value present AND no outdated value),
per-context sign test over the 9 contexts, and accuracy over all 947 questions (changed + unchanged + re-mentioned)."""
import json, math, random, sys
from collections import defaultdict
O = "/path/to/results/rii/"
L = lambda *fs: [r for f in fs for r in json.load(open(O + f))["rows"]]
U, UP = "g:ci30d4+frz+csk4:80:src:q", "g:ci30d4+frz:80:src:q"
RUNS = [("Qwen2.5-7B", ("I_ff_q7_a.json", "I_ff_q7_b.json", "I_ff_q7_c.json"), U), ("Qwen2.5-14B", ("I_ff_q14.json",), U),
        ("Qwen2.5-72B", ("Y_ff_q72.json",), U), ("Qwen3-8B", ("L_ff_q3.json",), U), ("Qwen3-30B-A3B", ("N_ff_q30.json",), U),
        ("Mistral-7B", ("I_ff_m7.json",), U), ("Llama-3.1-8B", ("I_ff_l8.json",), UP), ("Llama-3.3-70B", ("X_ff_l70.json",), UP),
        ("Gemma-3-12B", ("M_ff_gm12.json",), U), ("Gemma-3-27B", ("N_ff_gm27.json",), U)]
LOGB = {"Qwen2.5-7B": (.350, .588), "Qwen2.5-14B": (.644, .783), "Qwen2.5-72B": (.774, .842), "Qwen3-8B": (.115, .280), "Qwen3-30B-A3B": (.056, .198),
        "Mistral-7B": (.208, .692), "Llama-3.1-8B": (.481, .792), "Llama-3.3-70B": (.705, .842), "Gemma-3-12B": (.854, .880), "Gemma-3-27B": (.550, .660)}
def boot(d):   # d: {ctx: [diffs]} -> mean, 95% percentile CI resampling contexts
    c = [(sum(v), len(v)) for v in d.values()]; rng = random.Random(0); bs = []
    for _ in range(10000):
        s = [c[rng.randrange(len(c))] for _ in c]; bs.append(sum(a for a, _ in s) / sum(b for _, b in s))
    bs.sort(); return sum(a for a, _ in c) / sum(b for _, b in c), bs[250], bs[9749]
out = {}
for name, fs, arm in RUNS:
    R = L(*fs); keyf = lambda r: (r["ctx"], r["i"], r["conflict"], bool(r.get("rm")))
    B = {keyf(r): r for r in R if r["arm"] == "base"}; G = {keyf(r): r for r in R if r["arm"] == arm}
    assert set(B) == set(G), name
    ch = [k for k in B if k[2] and not k[3]]; assert len(ch) == 711, (name, len(ch))
    acc = lambda D, ks, f: sum(f(D[k]) for k in ks) / len(ks)
    lax = lambda r: bool(r["ok"]); strict = lambda r: bool(r["ok"]) and not bool(r["old"])
    b, g = acc(B, ch, lax), acc(G, ch, lax); assert abs(b - LOGB[name][0]) < .0011 and abs(g - LOGB[name][1]) < .0011, (name, b, g)
    both_b = sum(bool(B[k]["ok"]) and bool(B[k]["old"]) for k in ch) / 711; both_g = sum(bool(G[k]["ok"]) and bool(G[k]["old"]) for k in ch) / 711
    dS = defaultdict(list); dL = defaultdict(list); dA = defaultdict(list)
    for k in ch: dS[k[0]].append(strict(G[k]) - strict(B[k])); dL[k[0]].append(lax(G[k]) - lax(B[k]))
    for k in B: dA[k[0]].append(lax(G[k]) - lax(B[k]))
    per = {c: sum(v) / len(v) for c, v in dL.items()}; up = sum(v > 0 for v in per.values()); dn = sum(v < 0 for v in per.values())
    p_sign = sum(math.comb(up + dn, i) for i in range(up, up + dn + 1)) / 2 ** (up + dn) if up + dn else 1.0   # one-sided, ties dropped
    allk = list(B); n = len(allk)
    out[name] = dict(strict_base=acc(B, ch, strict), strict_rii=acc(G, ch, strict), strict_diff=boot(dS), lax_diff=boot(dL),
                     both_base=both_b, both_rii=both_g, ctx_up=up, ctx_down=dn, p_sign=p_sign, n_all=n,
                     all_base=acc(B, allk, lax), all_rii=acc(G, allk, lax), all_diff=boot(dA))
    o = out[name]
    print(f"{name:14s} strict {o['strict_base']:.3f}->{o['strict_rii']:.3f} d={o['strict_diff'][0]:+.3f} [{o['strict_diff'][1]:+.3f},{o['strict_diff'][2]:+.3f}]"
          f" | lax d={o['lax_diff'][0]:+.3f} | both-values {both_b:.3f}->{both_g:.3f} | ctx up {up} down {dn} p={p_sign:.4f}"
          f" | all {n}: {o['all_base']:.3f}->{o['all_rii']:.3f} d={o['all_diff'][0]:+.3f} [{o['all_diff'][1]:+.3f},{o['all_diff'][2]:+.3f}]")
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "docs/figs/review_checks.json", "w"), indent=1)

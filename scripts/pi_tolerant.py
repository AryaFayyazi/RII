"""POST-HOC sensitivity check (docs/rii.md, 2026-12-21/22; rule fixed there before use): PI-LLM answers whose format the scorer of record
(std/pidata.score: "The current value of KEY is VALUE") cannot read. Tolerant score = the scorer of record; for a key it does not find, the last
line "[bullet or number] [**]KEY[**]: VALUE". Same gold, same exact match. Stored answers of record of every model of Table 1; no model runs.
Per model: strict and tolerant accuracy of base and RII, share of keys without a value, paired difference (streams resampled, B = 10,000, seed 0).
Usage: python scripts/pi_tolerant.py RESULTS_DIR [OUT.json]"""
import json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from std.pidata import score, stream
R = sys.argv[1]; B = 10000
RUNS = {"q7": ["I_pi_q7_a", "I_pi_q7_b"], "q14": ["I_pi_q14"], "q72": ["Y_pi_q72"], "q3": ["L_pi_q3fix"], "q30": ["N_pi_q30"], "m7": ["I_pi_m7"], "l8": ["I_pi_l8"],
        "l70": ["X_pi_l70"], "gm12": ["M_pi_gm12"], "gm27": ["T1_pi_gm27"], "oss20": ["PF_pi_oss20"], "muse30": ["S_pi_muse30"], "q38": ["NW_pi_q38"], "gm4": ["NW_pi_gm4"]}
LINE = re.compile(r"^(?:[-*\u2022]|\d+[.)])?\s*(.+?)\s*:\s*(.+?)(?:\.\s|\.$|$)")
clean = lambda x: x.strip().strip("'\"").rstrip(".").lower()


def tolerant(ans, s):
    rep = {k.strip().strip("'\"").lower(): clean(v) for k, v in re.findall(r"[Tt]he current value of (.+?) is (.+?)(?:\.\s|\.$|\n|$)", ans)}
    alt = {}
    for ln in ans.split("\n"):
        m = LINE.match(ln.replace("**", "").strip())
        if m: alt[clean(m.group(1))] = clean(m.group(2))
    ok = miss = 0
    for k in s["keys"]:
        v = rep.get(k.lower(), alt.get(k.lower()))
        if v is None: miss += 1
        elif v == s["gold"][k].lower(): ok += 1
    n = len(s["keys"]); return ok / n, miss / n


def boot(d):
    rng = random.Random(0); n = len(d); bs = sorted(sum(d[rng.randrange(n)] for _ in d) / n for _ in range(B)); return sum(d) / n, bs[250], bs[9749]


if __name__ == "__main__":
    out = {}
    for t, fs in RUNS.items():
        rows = [r for f in fs for r in json.load(open(f"{R}/{f}.json"))["rows"] if r["U"] == 24]
        u = "g:ci30d4+frz:80:src:q" if t in ("l8", "l70") else "g:ci30d4+frz+csk4:80:src:q"; e = {}
        for name, arm in (("base", "base"), ("rii", u)):
            e[name] = {}
            for r in rows:
                if r["arm"].split("|")[0] != arm: continue
                s = stream(46, 24, r["seed"]); st = score(r["ans"], s); assert abs(st["acc"] - r["acc"]) < 1e-9, (t, name, r["seed"], st["acc"], r["acc"])
                assert r["seed"] not in e[name]; e[name][r["seed"]] = (st["acc"], st["miss"], *tolerant(r["ans"], s))
        assert set(e["base"]) == set(e["rii"]) and len(e["base"]) in (10, 20), (t, len(e["base"]), len(e["rii"]))
        mean = lambda n, i: sum(v[i] for v in e[n].values()) / len(e[n])
        o = out[t] = {n: dict(strict=mean(n, 0), strict_missing=mean(n, 1), tolerant=mean(n, 2), tolerant_missing=mean(n, 3)) for n in e}
        o["strict_diff"] = boot([e["rii"][k][0] - e["base"][k][0] for k in sorted(e["base"])]); o["tolerant_diff"] = boot([e["rii"][k][2] - e["base"][k][2] for k in sorted(e["base"])])
        f = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
        print(f"{t:6s} n={len(e['base'])}  strict {o['base']['strict']:.3f}->{o['rii']['strict']:.3f} {f(o['strict_diff'])} missing {o['base']['strict_missing']:.3f}/{o['rii']['strict_missing']:.3f}"
              f"  | tolerant {o['base']['tolerant']:.3f}->{o['rii']['tolerant']:.3f} {f(o['tolerant_diff'])} missing {o['base']['tolerant_missing']:.3f}/{o['rii']['tolerant_missing']:.3f}")
    for t, u in (("l8", "g:ci30d4+frz:80:src:q"), ("q7", "g:ci30d4+frz+csk4:80:src:q")):      # controls and ablation arms, against RII on the same 10 streams
        d = {}
        for f in (f"R_pi_{t}", f"R_pi_{t}_s", f"RV_pi_{t}"):
            for r in json.load(open(f"{R}/{f}.json"))["rows"]:
                if r["U"] == 24: s = stream(46, 24, r["seed"]); d.setdefault(r["arm"], {})[r["seed"]] = (r["acc"], *tolerant(r["ans"], s))
        for a, v in d.items():
            assert set(v) == set(d[u]), (t, a); o = out.setdefault("controls_" + t, {})[a] = {}
            for i, n in ((0, "strict"), (1, "tolerant")): o[n] = sum(x[i] for x in v.values()) / len(v); o[n + "_vs_rii"] = boot([v[k][i] - d[u][k][i] for k in sorted(v)])
            print(f"{t} {a:34s} strict {o['strict']:.3f} {o['strict_vs_rii'][0]:+.3f} [{o['strict_vs_rii'][1]:+.3f}, {o['strict_vs_rii'][2]:+.3f}]  tolerant {o['tolerant']:.3f} {o['tolerant_vs_rii'][0]:+.3f} [{o['tolerant_vs_rii'][1]:+.3f}, {o['tolerant_vs_rii'][2]:+.3f}]")
    if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"), indent=1)

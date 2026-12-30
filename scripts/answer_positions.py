"""Which update does the model report? (descriptive; existing PI-LLM test runs, no new model runs.) For every key of every stream the
answer is matched to the key's 24 values with the PI-LLM answer parser (std/pidata.score). Shares over all 46 keys x streams: one per
update index, plus "other" (the value of another key or text that is no value of this key) and "none" (key missing in the answer).
Same files as Table 1; the share of the last update must equal the logged accuracy.
Usage: python scripts/answer_positions.py RESULTS_DIR   (writes docs/figs/answer_pos.json)"""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from std.pidata import stream
R = sys.argv[1]
RUNS = {"q7": (["I_pi_q7_a", "I_pi_q7_b"], .017, .733), "q14": (["I_pi_q14"], .097, .763), "q72": (["Y_pi_q72"], .457, .664), "q3": (["L_pi_q3fix"], .171, .715),
        "q30": (["N_pi_q30"], .239, .561), "m7": (["I_pi_m7"], .012, .085), "l8": (["I_pi_l8"], .018, .110), "l70": (["X_pi_l70"], .196, .370), "gm12": (["M_pi_gm12"], .128, .526),
        "gm27": (["T1_pi_gm27"], .202, .776)}
PAT = r"[Tt]he current value of (.+?) is (.+?)(?:\.\s|\.$|\n|$)"                      # identical to std/pidata.score
out = {}
for m, (fs, lb, lu) in RUNS.items():
    rows = [r for f in fs for r in json.load(open(os.path.join(R, f + ".json")))["rows"]]; out[m] = {}
    u = "g:ci30d4+frz:80:src:q" if m in ("l8", "l70") else "g:ci30d4+frz+csk4:80:src:q"
    for name, arm, logged in (("base", "base", lb), ("rii", u, lu)):
        S = [r for r in rows if r["arm"] == arm]; h = [0] * 24; none = other = n = 0
        assert len(S) in (10, 20) and len({r["seed"] for r in S}) == len(S)
        for r in S:
            s = stream(46, 24, r["seed"])
            rep = {k.strip().strip("'\"").lower(): v.strip().strip("'\"").rstrip(".").lower() for k, v in re.findall(PAT, r["ans"])}
            for k in s["keys"]:
                n += 1; v = rep.get(k.lower()); H = [x.lower() for x in s["hist"][k]]
                if v is None: none += 1
                elif v in H: h[H.index(v)] += 1
                else: other += 1
        assert abs(h[-1] / n - logged) < 0.0011, (m, name, h[-1] / n, logged)
        out[m][name] = {"streams": len(S), "upd": [x / n for x in h], "other": other / n, "none": none / n}
    b, g = out[m]["base"], out[m]["rii"]
    print(f"{m:5s} first {b['upd'][0]:.3f} -> {g['upd'][0]:.3f} | stale (1-23) {sum(b['upd'][:-1]):.3f} -> {sum(g['upd'][:-1]):.3f} | latest {b['upd'][-1]:.3f} -> {g['upd'][-1]:.3f}"
          f" | other {b['other']:.3f} -> {g['other']:.3f} | none {b['none']:.3f} -> {g['none']:.3f}")
json.dump(out, open(os.path.join(ROOT, "docs", "figs", "answer_pos.json"), "w"), indent=1)

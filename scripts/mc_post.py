"""Post hoc, after PREREG MC: what do the models answer when RII loses a preference that still holds, and is the loss on both context lengths?
Usage: mc_post.py mc_v1.json OUT.json TAG=FILE ..."""
import json, re, sys
import numpy as np
C = {c["id"]: c for c in json.load(open(sys.argv[1]))["contexts"]}; low = lambda s: re.sub(r"[^\w ]+", " ", str(s).lower()).strip(); out = {}
text = {k: low(" ".join(t[1] for s in c["sessions"] for t in s["turns"])) for k, c in C.items()}
for s in sys.argv[3:]:
    t, f = s.split("=", 1); R = {(r["ctx"], r["i"], "base" if r["arm"] in ("base", "fbase") else "rw" if r["arm"] == "rw" else "rii"): r for r in json.load(open(f))["rows"]}
    lost = [r for (c, i, a), r in R.items() if a == "rii" and r["kind"] == "stable" and not r["ok"] and R[c, i, "base"]["ok"]]
    won = sum(a == "rii" and r["kind"] == "stable" and r["ok"] and not R[c, i, "base"]["ok"] for (c, i, a), r in R.items())
    same = 0; intext = 0
    for r in lost:
        q = C[r["ctx"]]["qs"]; p = low(r["pred"].split("\n")[0]); others = [low(x["gold"]) for x in q if x["kind"] == "stable" and x["attr"] == r["attr"] and x["gold"] != r["gold"]]
        same += any(o in p or (len(p) > 3 and p in o) for o in others); intext += len(p) > 2 and p in text[r["ctx"]]
    g = {}
    for part in ("half", "full"):
        for k in ("changed", "stable"): g[part, k] = np.mean([float(r["ok"]) - float(R[c, i, "base"]["ok"]) for (c, i, a), r in R.items() if a == "rii" and r["kind"] == k and r["part"] == part])
    out[t] = dict(lost=len(lost), won=int(won), another_asked_preference=same, other_words_from_chat=int(intext), **{f"{a}_{b}": float(v) for (a, b), v in g.items()}); print(t, out[t])
    for r in lost[:4]: print("    ", r["attr"], "| gold", r["gold"], "| answer", repr(r["pred"][:70]))
print("ALL lost", sum(v["lost"] for v in out.values()), "won", sum(v["won"] for v in out.values()), "another asked preference", sum(v["another_asked_preference"] for v in out.values()), "verbatim in chat", sum(v["other_words_from_chat"] for v in out.values()))
print({k: round(float(np.mean([v[k] for v in out.values()])), 3) for k in ("half_changed", "full_changed", "half_stable", "full_stable")})
json.dump(out, open(sys.argv[2], "w"), indent=1)

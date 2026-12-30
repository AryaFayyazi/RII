"""Gate between the engineering check and the test runs of a new model (PREREGISTRATION S). Exit 0 = run the tests. Criteria fixed before any data:
(1) the check finished; (2) mechanism off agrees with a stock attention of transformers: same next token at >= 95% of the positions of a full-length
dev context, or (amendment S-A1) at >= 99% with both in float32 on >= 3,000 tokens, where rounding plays no part; (3) eligibility: base answers at least half of the unchanged dev questions; (4) RII ran on all three tasks. RII's accuracy is NOT a criterion."""
import json, os, sys
O, t = sys.argv[1:3]; U = "g:ci30d4+frz+csk4:80:src:q"; ok = True
def need(c, msg):
    global ok; ok &= bool(c); print("ok  " if c else "FAIL", msg)
fs = {k: f"{O}/smoke{k}_{t}.json" for k in ("", "_ff", "_pi", "_hot")}
need(all(map(os.path.exists, fs.values())), "all four result files exist")
if not ok: sys.exit(1)
s = json.load(open(fs[""])); ag = {k: v["agree"] for k, v in s.items() if k in ("vs_eager", "vs_sdpa")}; f32 = s.get("vs_eager_fp32", {})
need((ag and max(ag.values()) >= .95) or (f32.get("agree", 0) >= .99 and f32.get("T", 0) >= 3000), f"next token equals stock attention: {ag}, float32 {f32}")
ff = json.load(open(fs["_ff"]))["rows"]; st = [r["ok"] for r in ff if r["arm"] == "base" and not r["conflict"] and not r.get("rm")]
need(len(st) > 0 and sum(st) / len(st) >= .5, f"base on unchanged dev questions: {sum(st)}/{len(st)}")
need(len({r["ctx"] for r in ff if r["arm"] == U}) == 2, "RII ran on both dev contexts")
need(sum(r["arm"] == U for r in json.load(open(fs["_pi"]))["rows"]) == 2, "RII ran on both PI dev streams")
hot = json.load(open(fs["_hot"]))["rows"]; need(len(hot) == 20 and all(U in r for r in hot), "RII ran on the 20 HotpotQA dev items")
sys.exit(0 if ok else 1)

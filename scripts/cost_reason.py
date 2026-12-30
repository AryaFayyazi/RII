"""PREREGISTRATION RV-D (docs/rii.md): RII against reasoning at equal time per question (external review of 2026-12-21, W4).

Accuracy comes from the reasoning test of record (scripts/think_run.py -> W_TAG.json, W_analysis_TAG.json; changed facts of FC-Fresh test3);
time comes from scripts/fast_bench.py on the same GPU type (CT_TAG.json: arms fbase = standard attention, fg = sparse RII; repeats, warm-up
discarded). Per arm, seconds per question when n questions share one context:
  base, budget b        read_base / n + (E[min(b, ntok)] + A) * tok_base
  RII,  no reasoning    read_rii  / n + A * tok_rii
  RII on the answer     (read_base + read_rii) / n + (E[min(b, ntok)] + A) * tok_base - A * tok_base + A * tok_rii   (thinks without RII, answers with it)
read = mean prefix time; tok = mean answer time / generated tokens; ntok = thinking length of each changed-fact question in W (full reasoning);
A = 32 answer tokens (max_new of the reasoning test) for every arm. n = 1 (one question per context) and n = mean questions per context in W.
Usage: python scripts/cost_reason.py TAG RESULTS_DIR [OUT.json]"""
import json, statistics as st, sys
t, R = sys.argv[1], sys.argv[2]; A = 32
ct = json.load(open(f"{R}/CT_{t}.json"))["rows"]; W = json.load(open(f"{R}/W_{t}.json"))["rows"]; acc = json.load(open(f"{R}/W_analysis_{t}.json"))
def m(arm, k): v = [r[k] / (r["new_tokens"] if k == "answer_s" else 1) for r in ct if r["arm"] == arm and not r.get("oom")]; return st.mean(v), (st.stdev(v) if len(v) > 1 else 0), len(v)
rb, rr, tb, tr = m("fbase", "prefix_s"), m("fg", "prefix_s"), m("fbase", "answer_s"), m("fg", "answer_s")
ch = [r for r in W if r["kind"] == "changed"]; nq = len(W) / len({r["ctx"] for r in W})
E = lambda b: st.mean(min(b, r["ntok"]) if b is not None else r["ntok"] for r in ch)
out = dict(gpu=sorted({r.get("gpu") for r in ct}), T=sorted({r["T"] for r in ct}), read_base=rb, read_rii=rr, tok_base=tb, tok_rii=tr, questions_per_context=nq, rows=[])
print(f"{t}: GPU {out['gpu']}, T {out['T']}; read base {rb[0]:.2f}+-{rb[1]:.2f} s, RII {rr[0]:.2f}+-{rr[1]:.2f} s (n={rb[2]}); "
      f"per token base {1000 * tb[0]:.1f} ms, RII {1000 * tr[0]:.1f} ms; {nq:.1f} questions per context")
for b in [0, 32, 64, 128, 256, 512, None]:
    k = "full" if b is None else str(b); e = E(b) if b != 0 else 0.0                # b = None is full thinking (bug fixed 2026-12-21 23:06: None was read as 0)
    for arm, a_ in (("base", acc[f"changed|{k}"]["base"]), ("RII on the answer", acc[f"changed|{k}"]["late"])):
        for n in (1, nq):
            s = (rb[0] / n + (e + A) * tb[0]) if arm == "base" else (rb[0] + rr[0]) / n + e * tb[0] + A * tr[0]
            if arm != "base" and b == 0: s = rr[0] / n + A * tr[0]          # no reasoning: only the RII cache is needed
            out["rows"].append(dict(arm=arm, budget=k, think_tokens=e, acc=a_, n=n, sec=s))
        print(f"budget {k:>4}  thinking {e:6.1f} tok  {arm:18s} acc {a_:.3f}   s/question: one per context {out['rows'][-2]['sec']:6.2f}, shared {out['rows'][-1]['sec']:6.2f}")
if len(sys.argv) > 3: json.dump(out, open(sys.argv[3], "w"), indent=1)

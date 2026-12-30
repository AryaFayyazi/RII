"""OAKS-Novel paired analysis pooled over models (written before any OAKS TEST data exist).

Each --pair FILE::REF::ARM is one model's oaks_run.py output. Items = (question, time step) rows of category --cat
(updated | first | cannot | all, or a comma list such as first,cannot). Statistic: mean over all selected items of (arm - ref) correctness. 95% CI: cluster bootstrap
with questions (qid) as clusters, resampled within each model (B = 10,000, seed 0); a question's time steps are strongly
correlated, so the question is the unit. Also printed (descriptive): per-model and per-book differences, and the official
OAKS 'simple accuracy' (per-question mean over its scored time steps, then mean over questions) for ref and arm over all items.
--bar X prints PASS iff the lower bound > X."""
import argparse, json, random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--pair", nargs="+", required=True); ap.add_argument("--cat", required=True)
ap.add_argument("--B", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bar", type=float, default=None); a = ap.parse_args()
models, books = [], defaultdict(list)
for spec in a.pair:
    f, ref, arm = spec.split("::"); allrows = json.load(open(f))["rows"]
    keys = [(r["qid"], r["chunk"]) for r in allrows]; assert len(keys) == len(set(keys)), "duplicate items"
    rows = [r for r in allrows if a.cat == "all" or r["cat"] in a.cat.split(",")]; assert rows, spec
    cl = defaultdict(lambda: [0.0, 0])
    for r in rows:
        d = float(r[arm]["ok"]) - float(r[ref]["ok"]); c = cl[r["qid"]]; c[0] += d; c[1] += 1; books[(spec, r["bid"])].append(d)
    cl = list(cl.values()); models.append(cl); n = len(rows)
    sa = {}
    for x in (ref, arm):
        q = defaultdict(list)
        for r in allrows: q[r["qid"]].append(float(r[x]["ok"]))
        sa[x] = sum(sum(v) / len(v) for v in q.values()) / len(q)
    print(f"{spec}: n={n} questions={len(cl)} ref={sum(float(r[ref]['ok']) for r in rows) / n:.3f} "
          f"arm={sum(float(r[arm]['ok']) for r in rows) / n:.3f} diff={sum(c[0] for c in cl) / n:+.3f}  "
          f"[official simple acc, all items: {sa[ref]:.3f} -> {sa[arm]:.3f}]")
for (spec, bid), v in sorted(books.items()):
    print(f"  {spec.split('/')[-1].split('::')[0]} {bid}: n={len(v)} diff={sum(v) / len(v):+.3f}")
tot = sum(c[0] for cl in models for c in cl); n = sum(c[1] for cl in models for c in cl); est = tot / n
rng = random.Random(a.seed); bs = []
for _ in range(a.B):
    s = m = 0
    for cl in models:
        for _ in cl:
            c = rng.choice(cl); s += c[0]; m += c[1]
    bs.append(s / m)
bs.sort(); lo, hi = bs[int(0.025 * a.B)], bs[int(0.975 * a.B) - 1]
v = "" if a.bar is None else f"  bar lo > {a.bar:+.2f}: {'PASS' if lo > a.bar else 'FAIL'}"
print(f"POOLED {a.cat} arm - ref = {est:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  n={n} models={len(models)}{v}")

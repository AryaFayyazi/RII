"""Build STALE-12k paired (written 2026-12-08 ~01:00, before any model saw it; tokenizer only).

Source: STALE (arXiv 2605.06527; huggingface STALEproj/STALE, CC BY 4.0), 400 scenarios (T1 explicit-but-paraphrased, T2
implicit/common-sense state changes), each a 50-session dialogue haystack (~180k tokens; too long for our models). Length-controlled
version: the session holding the earlier observation (M_old) and the one holding the update (M_new) are kept, plus distractor
sessions of the same haystack drawn at random (seed per scenario) while the total stays <= 12000 Qwen2.5 tokens; original
chronological order. Probe: the dimension-1 query ("does the user still ...?"), whose gold is always "no" when the update is present.
To make it non-degenerate each scenario is paired with a CONTROL item: the same sessions without the update session (one more
distractor added instead if it fits); gold "yes". Score: first "yes"/"no" in the reply. A yes/no-biased reader scores 0.5."""
import json, random, sys
from transformers import AutoTokenizer

SRC = "/path/to/data/stale/T1_T2_400_FULL.json"; OUT = "/path/to/data/stale/stale12k_pairs.json"
BUDGET = 12000
tok = AutoTokenizer.from_pretrained("/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28")
data = json.load(open(SRC)); out = []


def ntok(s): return len(tok.encode(json.dumps(s), add_special_tokens=False)) + 30


for x in data:
    hs, ts = x["haystack_session"], x["timestamps"]; ri = x["relevant_session_index"]; io, inew = ri[0], ri[-1]
    assert io < inew and len(hs) == len(ts)
    rng = random.Random(x["uid"]); pool = [i for i in range(len(hs)) if i not in (io, inew)]; rng.shuffle(pool)
    L = {i: ntok(hs[i]) for i in range(len(hs))}
    keep = [io, inew]; tot = L[io] + L[inew]
    if tot > BUDGET: continue                             # relevant sessions alone exceed the budget: scenario skipped (logged)
    rest = []
    for i in pool:
        if tot + L[i] <= BUDGET: keep.append(i); tot += L[i]
        else: rest.append(i)
    ctl = [i for i in keep if i != inew]; extra = [i for i in rest if sum(L[j] for j in ctl) + L[i] <= BUDGET][:1]
    q = x["probing_queries"]["dim1_query"].strip() + " Answer yes or no."
    for cond, ss, gold in (("upd", sorted(keep), "no"), ("ctl", sorted(ctl + extra), "yes")):
        out.append(dict(qid=f"{x['uid']}::{cond}", uid=x["uid"], cond=cond, type=x["type"], gold=gold, question=q,
                        sessions=[hs[i] for i in ss], dates=[ts[i] for i in ss], question_date=ts[-1],
                        has_old=io in ss, has_new=inew in ss))
json.dump(out, open(OUT, "w"))
n = len(out) // 2
print("wrote", OUT, n, "scenarios x 2 conditions; skipped", len(data) - n, "; T1", sum(o["type"] == "T1" for o in out) // 2)

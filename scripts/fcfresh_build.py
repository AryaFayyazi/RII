"""Build FC-fresh contexts (std/fcfresh.py) from MemoryAgentBench's sh_262k fact pool, matched to the official sh_6k
context's structure: 161 two-fact conflict slots + 133 single-fact (static) slots = 455 facts, random order with each
conflict pair kept in pool order (pool order = MAB's old->new order: 161/161 pairs of sh_6k agree), statics chosen among
facts sharing an entity with the context (MAB contexts: every fact shares an entity). 100 questions per context with
MAB's ratio, 79 conflict / 21 static. Conflict slots are disjoint across contexts. Slots asked in any official MAB FC
sh question (6k/32k/64k/262k) are never used, so FC-fresh questions never overlap R1 data.
Split (fixed here, before any model run): contexts 0-7 = dev, 8-27 = test."""
import json, os, random, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from std import fcfresh as FF

OUT = "/path/to/data/upd/fcfresh/fcfresh_v1.json"
d = pd.read_parquet("/path/to/data/upd/mab/cr.parquet")
CTX = {r["metadata"]["source"]: r for _, r in d.iterrows()}
pool = re.findall(r"(?m)^\d+\. (.*)$", CTX["factconsolidation_sh_262k"]["context"])
banned = set()
for s in ("6k", "32k", "64k", "262k"):
    r = CTX[f"factconsolidation_sh_{s}"]; facts = re.findall(r"(?m)^\d+\. (.*)$", r["context"])
    qmap = {it["q"]: (it["rel"], it["subj"]) for it in FF.items(facts)}
    for q in r["questions"]:
        if q in qmap: banned.add(qmap[q])
        for rel, (_, qt) in enumerate(FF.REL):            # also ban by subject string for unparsed/mismatched questions
            pre, post = qt.split("{}")
            if q.startswith(pre) and q.endswith(post): banned.add((rel, q[len(pre):len(q) - len(post)]))
P = [FF.parse(f) for f in pool]
slots = collections.defaultdict(list)
for i, p in enumerate(P):
    if p: slots[(p[0], p[1])].append(i)
conf = [k for k, v in slots.items() if len(v) == 2 and k not in banned and pool[v[0]] != pool[v[1]]
        and P[v[0]][2] != P[v[1]][2]]
stat = [k for k, v in slots.items() if len(v) == 1 and k not in banned]
ent = collections.defaultdict(set)
for k in stat:
    i = slots[k][0]; ent[P[i][1]].add(k); ent[P[i][2]].add(k)
rng = random.Random(20261204); rng.shuffle(conf)
NC, NS, NQC, NQS, NCTX = 161, 133, 79, 21, 28   # 28: the pool has static slots for 28 full contexts
assert len(conf) >= NC * NCTX, len(conf)
used_stat = set(); contexts = []
for c in range(NCTX):
    cs = conf[c * NC:(c + 1) * NC]; facts = [i for k in cs for i in slots[k]]
    ents = {e for i in facts for e in (P[i][1], P[i][2])}
    cand = sorted({k for e in ents for k in ent[e]} - used_stat)
    rng.shuffle(cand); ss = cand[:NS]
    if len(ss) < NS:
        rest = [k for k in stat if k not in used_stat and k not in set(ss)]; rng.shuffle(rest); ss += rest[:NS - len(ss)]
    used_stat |= set(ss); facts += [slots[k][0] for k in ss]
    order = facts[:]; rng.shuffle(order)
    pos = {i: n for n, i in enumerate(order)}
    for k in cs:                                            # keep each pair in pool (old -> new) order
        a, b = slots[k]; pa, pb = sorted((pos[a], pos[b])); order[pa], order[pb] = a, b
    text = [pool[i] for i in order]
    its = {(it["rel"], it["subj"]): it for it in FF.items(text)}
    qc = [its[k] for k in cs if k in its and its[k]["conflict"]]; qs_ = [its[k] for k in ss if k in its and not its[k]["conflict"]]
    rng.shuffle(qc); rng.shuffle(qs_)
    qs = qc[:NQC] + qs_[:NQS]; rng.shuffle(qs)
    contexts.append(dict(id=c, split="dev" if c < 8 else "test", facts=text,
                         qs=[dict(q=x["q"], gold=x["gold"], conflict=x["conflict"], olds=x["olds"]) for x in qs]))
    assert len(text) == NC * 2 + NS and len(qs) == NQC + NQS, (c, len(text), len(qs))
# Second question set (added 2026-12-04 21:20 after FC-fresh dev showed few such items; contexts and qs unchanged, no rng):
# qs_rm = every static slot whose subject string appears in a *later* fact of the context (a cross-relation re-mention,
# the case where plain RII harmed static facts on official FC sh_6k: 6/9 broken vs 1/17 without re-mention).
for c in contexts:
    have = {x["q"] for x in c["qs"]}; c["qs_rm"] = []
    for it in FF.items(c["facts"]):
        if it["conflict"] or it["q"] in have or (it["rel"], it["subj"]) in banned: continue
        if any(it["subj"] in f for f in c["facts"][it["line"] + 1:]):
            c["qs_rm"].append(dict(q=it["q"], gold=it["gold"], conflict=False, olds=[]))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(dict(source="MemoryAgentBench factconsolidation_sh_262k pool", seed=20261204, banned=len(banned), contexts=contexts),
          open(OUT, "w"))
print("banned", len(banned), "conflict slots available", len(conf), "->", OUT)

"""Build FC-fresh v3 (split "test3"): counterfactual updates of single-version facts (written 2026-12-07 ~15:00, before any model
saw these contexts; no model is used here).

v1/v2 exhausted the pool's natural two-version (conflict) slots. v3 creates new conflicts the way MemoryAgentBench/MQuAKE do: an
original pool fact (rel, subj, obj) is followed, later in the context, by a counterfactual fact with the same template and a different
object obj' of the same relation drawn from the pool (gold = obj'). Sources: single-version (static) slots of the sh_262k pool, never
asked in any official MAB question (banned excluded) and never a static of a v1 DEV context (those were used for tuning). Each context:
161 counterfactual conflict slots + 133 static slots (statics share an entity with the context where possible, as in v1), random order
with each pair kept old -> new; 79 conflict + 21 static questions; qs_rm as in v1. Every slot is used in at most one context.
Earlier use of these slots: as statics (fact text, and for some a static question) in v1 test / v2 contexts; never as a conflict."""
import json, os, random, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fcfresh_build.py")).read()
exec(src.split("NC, NS, NQC, NQS, NCTX")[0])            # v1 pool parsing: pool, P, slots, banned, conf, stat, ent, FF
NC, NS, NQC, NQS = 161, 133, 79, 21
OUT = "/path/to/data/upd/fcfresh/fcfresh_v3.json"
assert not os.path.exists(OUT), "v3 exists; never rebuild"
v1 = json.load(open("/path/to/data/upd/fcfresh/fcfresh_v1.json"))
fid = {pool[i]: i for i in range(len(pool))}
dev_stat = set()
for c in v1["contexts"]:
    if c["split"] != "dev": continue
    for f in c["facts"]:
        p = P[fid[f]]
        if p and (p[0], p[1]) in stat and len(slots[(p[0], p[1])]) == 1: dev_stat.add((p[0], p[1]))
avail = sorted(k for k in stat if k not in dev_stat)
objs = collections.defaultdict(set)                     # objects seen per relation (any pool fact)
for p in P:
    if p: objs[p[0]].add(p[2])
objs = {r: sorted(v) for r, v in objs.items()}
rng = random.Random(20261208); rng.shuffle(avail)
NCTX = len(avail) // (NC + NS)
used = set(); contexts = []; ent_av = collections.defaultdict(set)
for k in avail:
    i = slots[k][0]; ent_av[P[i][1]].add(k); ent_av[P[i][2]].add(k)


def counterfactual(i):
    """Sentence of pool fact i with its object replaced by another object of the same relation (re-parsed to check)."""
    rel, subj, obj = P[i]; f = pool[i]; assert f.endswith(obj + "."), f
    for _ in range(100):
        o2 = rng.choice(objs[rel])
        if o2 == obj or obj in o2 or o2 in obj: continue
        g = f[:len(f) - len(obj) - 1] + o2 + "."
        if FF.parse(g) == (rel, subj, o2): return g
    return None


for c in range(NCTX):
    cs, pairs = [], []
    for k in avail:
        if len(cs) == NC: break
        if k in used: continue
        g = counterfactual(slots[k][0])
        if g is None: continue
        cs.append(k); used.add(k); pairs.append((pool[slots[k][0]], g))
    ents = {e for k in cs for e in (P[slots[k][0]][1], P[slots[k][0]][2])}
    cand = sorted({k for e in ents for k in ent_av[e]} - used); rng.shuffle(cand); ss = cand[:NS]
    if len(ss) < NS:
        rest = [k for k in avail if k not in used and k not in set(ss)]; ss += rest[:NS - len(ss)]
    used |= set(ss)
    sent = [x for pr in pairs for x in pr] + [pool[slots[k][0]] for k in ss]
    order = list(range(len(sent))); rng.shuffle(order); pos = {i: n for n, i in enumerate(order)}
    for n in range(len(pairs)):                         # keep each pair old (original) -> new (counterfactual)
        a, b = 2 * n, 2 * n + 1; pa, pb = sorted((pos[a], pos[b])); order[pa], order[pb] = a, b
    text = [sent[i] for i in order]
    its = {(it["rel"], it["subj"]): it for it in FF.items(text)}
    qc = [its[k] for k in cs if k in its and its[k]["conflict"]]; qs_ = [its[k] for k in ss if k in its and not its[k]["conflict"]]
    rng.shuffle(qc); rng.shuffle(qs_)
    qs = qc[:NQC] + qs_[:NQS]; rng.shuffle(qs)
    assert len(text) == NC * 2 + NS and len(qs) == NQC + NQS, (c, len(text), len(qs))
    for x in qc[:NQC]:                                  # gold = the counterfactual (newer) object
        assert x["gold"] == FF.parse(pairs[cs.index((x["rel"], x["subj"]))][1])[2]
    contexts.append(dict(id=c, split="test3", facts=text,
                         qs=[dict(q=x["q"], gold=x["gold"], conflict=x["conflict"], olds=x["olds"]) for x in qs]))
for c in contexts:
    have = {x["q"] for x in c["qs"]}; c["qs_rm"] = []
    for it in FF.items(c["facts"]):
        if it["conflict"] or it["q"] in have or (it["rel"], it["subj"]) in banned: continue
        if any(it["subj"] in f for f in c["facts"][it["line"] + 1:]):
            c["qs_rm"].append(dict(q=it["q"], gold=it["gold"], conflict=False, olds=[]))
prev = set()
for f in ("fcfresh_v1.json", "fcfresh_v2.json"):
    for c in json.load(open("/path/to/data/upd/fcfresh/" + f))["contexts"]:
        prev |= {q["q"] for q in c["qs"] if q["conflict"]}
assert not any(q["q"] in prev for c in contexts for q in c["qs"] if q["conflict"]), "conflict question asked before"
json.dump(dict(source="MemoryAgentBench sh_262k pool, counterfactual updates of single-version facts (v3)", seed=20261208,
               banned=len(banned), contexts=contexts), open(OUT, "w"))
print("contexts", len(contexts), "avail", len(avail), "dev statics excluded", len(dev_stat),
      "conflict qs", sum(q["conflict"] for c in contexts for q in c["qs"]), "static qs", sum(not q["conflict"] for c in contexts for q in c["qs"]),
      "rm", sum(len(c["qs_rm"]) for c in contexts), "->", OUT)

"""Build FC-fresh v2 (14 contexts, split "test2") for a second, fresh confirmation (written 2026-12-06, after F was unblinded,
before any model saw these contexts). Same construction as scripts/fcfresh_build.py (v1), except:
* conflict slots: the next 14*161 slots of v1's shuffled conflict list (v1 used the first 28*161) -> every conflict question is new;
* static slots: the static pool is exhausted by v1 (3758 slots, 3724 used), so statics are drawn from slots v1 used in its TEST
  contexts (8-27) or never used; statics of v1 DEV contexts (0-7, used for tuning) are excluded. Statics therefore repeat fact
  sentences seen (in other contexts) in confirmation F; they were never used for selection or tuning;
* rng seed 20261207 for static choice, fact order and question sampling.
qs_rm (re-mentioned statics) built as in v1."""
import json, os, random, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fcfresh_build.py")).read()
exec(src.split("NC, NS, NQC, NQS, NCTX")[0])            # v1 pool parsing, banned slots, conf (shuffled, seed 20261204), stat, ent
NC, NS, NQC, NQS = 161, 133, 79, 21
v1 = json.load(open("/path/to/data/upd/fcfresh/fcfresh_v1.json"))
fid = {pool[i]: i for i in range(len(pool))}
dev_stat = set()
for c in v1["contexts"]:
    if c["split"] != "dev": continue
    for f in c["facts"]:
        p = P[fid[f]]
        if p and (p[0], p[1]) in stat and len(slots[(p[0], p[1])]) == 1: dev_stat.add((p[0], p[1]))
used_conf_v1 = set(conf[:NC * 28])
NCTX = (len(conf) - NC * 28) // NC; assert NCTX == 14, NCTX
OUT = "/path/to/data/upd/fcfresh/fcfresh_v2.json"
assert not os.path.exists(OUT), "v2 exists; never rebuild"
rng = random.Random(20261207); used_stat = set(dev_stat); contexts = []
for c in range(NCTX):
    cs = conf[NC * 28 + c * NC: NC * 28 + (c + 1) * NC]; assert not (set(cs) & used_conf_v1)
    facts = [i for k in cs for i in slots[k]]
    ents = {e for i in facts for e in (P[i][1], P[i][2])}
    cand = sorted({k for e in ents for k in ent[e]} - used_stat)
    rng.shuffle(cand); ss = cand[:NS]
    if len(ss) < NS:
        rest = sorted(k for k in stat if k not in used_stat and k not in set(ss)); rng.shuffle(rest); ss += rest[:NS - len(ss)]
    used_stat |= set(ss); facts += [slots[k][0] for k in ss]
    order = facts[:]; rng.shuffle(order)
    pos = {i: n for n, i in enumerate(order)}
    for k in cs:
        a, b = slots[k]; pa, pb = sorted((pos[a], pos[b])); order[pa], order[pb] = a, b
    text = [pool[i] for i in order]
    its = {(it["rel"], it["subj"]): it for it in FF.items(text)}
    qc = [its[k] for k in cs if k in its and its[k]["conflict"]]; qs_ = [its[k] for k in ss if k in its and not its[k]["conflict"]]
    rng.shuffle(qc); rng.shuffle(qs_)
    qs = qc[:NQC] + qs_[:NQS]; rng.shuffle(qs)
    contexts.append(dict(id=c, split="test2", facts=text,
                         qs=[dict(q=x["q"], gold=x["gold"], conflict=x["conflict"], olds=x["olds"]) for x in qs]))
    assert len(text) == NC * 2 + NS and len(qs) == NQC + NQS, (c, len(text), len(qs))
for c in contexts:
    have = {x["q"] for x in c["qs"]}; c["qs_rm"] = []
    for it in FF.items(c["facts"]):
        if it["conflict"] or it["q"] in have or (it["rel"], it["subj"]) in banned: continue
        if any(it["subj"] in f for f in c["facts"][it["line"] + 1:]):
            c["qs_rm"].append(dict(q=it["q"], gold=it["gold"], conflict=False, olds=[]))
v1q = {q["q"] for c in v1["contexts"] for q in c["qs"] if q["conflict"]}
assert not any(q["q"] in v1q for c in contexts for q in c["qs"] if q["conflict"]), "conflict question overlaps v1"
json.dump(dict(source="MemoryAgentBench factconsolidation_sh_262k pool (v2)", seed=20261207, banned=len(banned), contexts=contexts),
          open(OUT, "w"))
print("contexts", len(contexts), "dev statics excluded", len(dev_stat), "conflict qs", sum(q["conflict"] for c in contexts for q in c["qs"]),
      "static qs", sum(not q["conflict"] for c in contexts for q in c["qs"]), "rm", sum(len(c["qs_rm"]) for c in contexts), "->", OUT)

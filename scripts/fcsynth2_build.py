"""Build FC-synth-2 (2026-12-08 ~00:30; 10 fresh test contexts "stest2", seed 20261212, subject names disjoint from FC-synth;
otherwise identical to the FC-synth builder below). Original docstring:
Build FC-synth (written 2026-12-07 ~19:30, before any model saw these contexts; no model is used here).

Why: FC-fresh v3 used up MemoryAgentBench's fact pool, and I/J showed that U's remaining cost is on *unchanged* facts that share a
relation template or a value with other facts, or are re-mentioned. FC-synth gives unlimited fresh, disjoint dev/test data in the
MAB FactConsolidation format with those categories controlled. Subjects are fictional names (no world knowledge can answer or
interfere); relation templates and question templates are MAB's 40 (std/fcfresh.py REL); objects are real objects of the same
relation from the sh_262k pool (so values recur across facts, as in MAB).

Each context: 120 conflict slots (old fact, later a counterfactual with another object of the same relation; gold = new),
140 static slots (stated once), 40 re-mentioned static slots (the identical sentence stated twice) = 460 facts, random order
with old -> new kept. ~1/3 of subjects carry two slots (entity sharing, as in MAB). Questions: 60 conflict + 40 static in qs,
40 re-mentioned statics in qs_rm (fcfresh_run.py schema). Splits fixed here: contexts 0-3 "sdev" (selection only), 4-13 "stest"
(confirmation only). Subject names are unique across all contexts."""
import json, os, random, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fcfresh_build.py")).read()
exec(src.split("NC, NS, NQC, NQS, NCTX")[0])            # v1 pool parsing: pool, P, FF (relation regexes / question templates)
OUT = "/path/to/data/upd/fcfresh/fcsynth2.json"
assert not os.path.exists(OUT), "FC-synth-2 exists; never rebuild"
OLD = json.load(open("/path/to/data/upd/fcfresh/fcsynth.json"))
NCONF, NSTAT, NRM, QC, QS, QRM, NDEV, NTEST = 120, 140, 40, 60, 40, 40, 0, 10


def fact_template(rx):
    t = rx.pattern[1:-1].replace("(?P<s>.+)", "{s}").replace("(?P<o>.+)", "{o}").replace("\\.", ".")
    assert "\\" not in t and "(" not in t and t.endswith("."), t
    return t


TPL = [fact_template(rx) for rx, _ in FF.REL]
objs = collections.defaultdict(set)
for p in P:
    if p: objs[p[0]].add(p[2])
objs = {r: sorted(v) for r, v in objs.items() if len(v) >= 5}
RELS = sorted(objs)
rng = random.Random(20261212)
ON = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "kr", "tr", "st", "th", "sh", "gl"]
NU = ["a", "e", "i", "o", "u", "ai", "ei", "ou", "ia"]
CO = ["", "", "n", "r", "l", "s", "th", "nd", "rk", "sk"]


def word(n):
    return "".join(rng.choice(ON) + rng.choice(NU) + rng.choice(CO) for _ in range(n)).capitalize()


used_names = set()
for c in OLD["contexts"]:                               # FC-synth-2: never reuse an FC-synth subject name
    for f in c["facts"]:
        for rx, _ in FF.REL:
            mm = rx.match(f)
            if mm: used_names.add(mm["s"]); break
N_OLD = len(used_names)


def name():
    while True:
        nm = f"{word(rng.choice([2, 3]))} {word(rng.choice([2, 3]))}"
        if nm not in used_names: used_names.add(nm); return nm


def sent(rel, s, o):
    f = TPL[rel].format(s=s, o=o); m = FF.REL[rel][0].match(f); assert m and m["s"] == s and m["o"] == o, f; return f


contexts = []
for cid in range(NDEV + NTEST):
    nslot = NCONF + NSTAT + NRM; subj = []
    while len(subj) < nslot:                              # ~1/3 of subjects carry two slots (different relations)
        nm = name(); subj += [nm, nm] if rng.random() < 0.5 else [nm]
    subj = subj[:nslot]; slots = []; seen = set()
    for s in subj:
        while True:
            r = rng.choice(RELS)
            if (s, r) not in seen: seen.add((s, r)); break
        slots.append((s, r))
    rng.shuffle(slots)
    conf, stat, rm = slots[:NCONF], slots[NCONF:NCONF + NSTAT], slots[NCONF + NSTAT:]
    items = []                                            # (sentence, group id, order within group)
    qconf, qstat, qrm = [], [], []
    for g, (s, r) in enumerate(conf):
        o_old, o_new = rng.sample(objs[r], 2)
        items += [(sent(r, s, o_old), ("c", g), 0), (sent(r, s, o_new), ("c", g), 1)]
        qconf.append(dict(q=FF.REL[r][1].format(s), gold=o_new, conflict=True, olds=[o_old]))
    for g, (s, r) in enumerate(stat):
        o = rng.choice(objs[r]); items.append((sent(r, s, o), ("s", g), 0))
        qstat.append(dict(q=FF.REL[r][1].format(s), gold=o, conflict=False, olds=[]))
    for g, (s, r) in enumerate(rm):
        o = rng.choice(objs[r]); f = sent(r, s, o); items += [(f, ("r", g), 0), (f, ("r", g), 1)]
        qrm.append(dict(q=FF.REL[r][1].format(s), gold=o, conflict=False, olds=[]))
    rng.shuffle(items)
    pos = collections.defaultdict(list)                   # keep old -> new inside each conflict pair
    for i, it in enumerate(items): pos[it[1]].append(i)
    for gk, ix in pos.items():
        grp = sorted((items[i] for i in ix), key=lambda t: t[2])
        for i, it in zip(sorted(ix), grp): items[i] = it
    qi = rng.sample(range(NCONF), QC); si = rng.sample(range(NSTAT), QS); ri = rng.sample(range(NRM), QRM)
    qs = [qconf[i] for i in qi] + [qstat[i] for i in si]; rng.shuffle(qs)
    contexts.append(dict(id=cid, split="stest2", facts=[t[0] for t in items], qs=qs,
                         qs_rm=[qrm[i] for i in ri]))
    F = contexts[-1]["facts"]; at = {}
    for i, f in enumerate(F): at.setdefault(f, []).append(i)
    for g, (s_, r) in enumerate(conf):                   # sanity: each conflict pair present once, old before new
        o_old = qconf[g]["olds"][0]; o_new = qconf[g]["gold"]
        assert len(at[sent(r, s_, o_old)]) == 1 and at[sent(r, s_, o_old)][0] < at[sent(r, s_, o_new)][0]
    for g, (s_, r) in enumerate(rm): assert len(at[sent(r, s_, qrm[g]["gold"])]) == 2
    assert len(F) == 2 * NCONF + NSTAT + 2 * NRM
names_per_ctx = [{q["q"] for q in c["qs"] + c["qs_rm"]} for c in contexts]
json.dump(dict(source="synthetic subjects; MAB relation templates; sh_262k objects", seed=20261209, contexts=contexts),
          open(OUT, "w"), indent=0)
print("wrote", OUT, len(contexts), "contexts;", sum(c["split"] == "sdev" for c in contexts), "sdev;",
      sum(len(c["qs"]) + len(c["qs_rm"]) for c in contexts), "questions; relations", len(RELS))

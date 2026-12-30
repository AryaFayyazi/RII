"""K-Cal: synthetic calibration contexts for choosing the number of retrieval heads K (scripts/k_select.py). No human labels: the
generator knows every answer. 60 exchangeable contexts (seed 2028, i.i.d. draws), each with 24 invented people, 6 per condition:
  single     one city, mentioned once                  -> unchanged   (harm)
  reinforce  the same city stated 4 times              -> unchanged   (harm)
  add        one city, then three other attributes     -> unchanged   (harm)
  replace    four different cities                     -> latest city (gain)
Names, values, templates and format are those of FC-Sel (scripts/fcsel_build.py); the contexts are new and shorter.
Usage: python scripts/kcal_build.py OUT.json"""
import json, os, random, re, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fcsel_build.py")).read()
ns = {}; exec(src[src.index("FIRST = ["):src.index("CATS = (")], ns)                 # reuse the word lists, run nothing else
FIRST, LAST, CITY, OTHER, CITY_T = (ns[k] for k in ("FIRST", "LAST", "CITY", "OTHER", "CITY_T"))
CATS, PER, K, N = ("single", "reinforce", "add", "replace"), 6, 4, 60


def context(rng, cid):
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], len(CATS) * PER); seqs, qs = [], []
    for ci, cat in enumerate(CATS):
        for x in names[ci * PER:(ci + 1) * PER]:
            v = rng.sample(CITY, K); oth = rng.sample(OTHER, K - 1)
            facts = {"single": [CITY_T.format(x=x, v=v[0])], "reinforce": [CITY_T.format(x=x, v=v[0])] * K,
                     "add": [CITY_T.format(x=x, v=v[0])] + [f"{x} " + t.format(v=rng.choice(vals)) for t, vals in oth],
                     "replace": [CITY_T.format(x=x, v=c) for c in v]}[cat]
            up = cat == "replace"; seqs.append(facts)
            qs.append(dict(q=f"In which city does {x} live?", gold=v[-1] if up else v[0], olds=v[:-1] if up else [], conflict=up, cat=cat))
    slots = [i for i, s in enumerate(seqs) for _ in s]; rng.shuffle(slots); nxt = [0] * len(seqs); facts = []
    for i in slots: facts.append(seqs[i][nxt[i]]); nxt[i] += 1
    order = list(range(len(qs))); rng.shuffle(order)
    return dict(id=cid, split="cal", facts=facts, qs=[qs[i] for i in order], qs_rm=[])


rng = random.Random(2028); ctxs = [context(rng, 500 + i) for i in range(N)]
for c in ctxs:
    for q in c["qs"]:
        x = re.search(r"does (.+) live", q["q"]).group(1); mine = [f for f in c["facts"] if f.startswith(x + " ")]
        cities = [f.split("city of ")[1][:-1] for f in mine if "city of" in f]
        assert len(mine) == (1 if q["cat"] == "single" else K) and q["gold"] == cities[-1] and (len(set(cities)) > 1) == q["conflict"]
json.dump(dict(source="K-Cal, scripts/kcal_build.py", seed=2028, contexts=ctxs), open(sys.argv[1], "w"), indent=0)
print(len(ctxs), "contexts,", sum(len(c["qs"]) for c in ctxs), "questions,", len(ctxs[0]["facts"]), "facts each")

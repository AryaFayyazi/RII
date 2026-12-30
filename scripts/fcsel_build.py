"""FC-Sel: a controlled test of WHEN inhibition is wanted (pre-submission review, 2026-12-17).

Every tested person is mentioned exactly K = 4 times, so the number of repeated cues is matched across four conditions:
  replace    "X lives in the city of A1." ... A2 ... A3 ... A4     ask the current city   -> A4  (inhibition helps)
  reinforce  "X lives in the city of A."  ... A  ... A  ... A      ask the current city   -> A   (nothing changed)
  add        "X lives in the city of A."  then three OTHER facts   ask the city           -> A   (old fact still valid)
             about X (employer, language, sport; order random)
  history    as replace                                            ask the FIRST city     -> A1  (the old value is wanted)
Facts are numbered and shuffled across people; each person's own facts keep their order. Format = FC-Fresh (MemoryAgentBench
prompt, substring scoring by scripts/fcfresh_run.py): contexts with "facts", "qs" (q, gold, conflict, olds) and, per
question, "cat". People are invented (first name + surname drawn independently); values come from fixed lists.
Usage: python scripts/fcsel_build.py OUT.json   (deterministic, seed 2027; 2 dev contexts, 20 test contexts)"""
import json, random, sys

FIRST = ["Amara", "Bennett", "Calla", "Dorian", "Elsa", "Felix", "Greta", "Hector", "Ines", "Jonah", "Kira", "Lionel", "Maren",
         "Nico", "Odile", "Pavel", "Quinn", "Rosa", "Silas", "Tamsin", "Ulric", "Vera", "Wendell", "Xenia", "Yusuf", "Zelda",
         "Anouk", "Bram", "Cosima", "Desmond", "Elio", "Fiora", "Gideon", "Hana", "Ivo", "Juno", "Kasper", "Leona", "Milo",
         "Nadia", "Orrin", "Petra", "Rafael", "Sabine", "Tobias", "Una", "Viggo", "Wilma"]
LAST = ["Achterberg", "Bellweather", "Castellanos", "Drummond", "Eckhart", "Falkenrath", "Gallagher", "Halvorsen", "Iwasaki",
        "Jablonski", "Kettering", "Lindqvist", "Marchetti", "Nakashima", "Oyelaran", "Pemberton", "Quintero", "Rasmussen",
        "Sorensen", "Thackeray", "Uchenna", "Valdivia", "Whitlock", "Yamazaki", "Zielinski", "Abernathy", "Brightwater",
        "Corrigan", "Delacroix", "Esterhazy", "Fairbanks", "Gustafsson", "Hollister", "Ingersoll", "Joubert", "Kowalczyk"]
CITY = ["Lisbon", "Oslo", "Nairobi", "Kyoto", "Lima", "Tallinn", "Porto", "Dakar", "Hanoi", "Quito", "Bergen", "Krakow", "Seville",
        "Tbilisi", "Valparaiso", "Adelaide", "Calgary", "Marrakesh", "Ljubljana", "Cork", "Gdansk", "Bologna", "Montevideo",
        "Hobart", "Antwerp", "Salzburg", "Busan", "Cusco", "Zanzibar", "Reykjavik", "Riga", "Nantes", "Malmo", "Leipzig"]
OTHER = [("works for the company {v}.", ["Halcyon Labs", "Northwind Freight", "Bluefin Analytics", "Copperleaf Foods",
                                         "Granite Peak Energy", "Silverline Media", "Orchard Robotics", "Tidewater Health"]),
         ("speaks the language {v}.", ["Portuguese", "Norwegian", "Swahili", "Japanese", "Estonian", "Polish", "Georgian", "Icelandic"]),
         ("plays the sport {v}.", ["badminton", "water polo", "fencing", "curling", "squash", "lacrosse", "rowing", "handball"])]
CITY_T = "{x} lives in the city of {v}."
CATS = ("replace", "reinforce", "add", "history")
K, PER = 4, 12                                        # mentions per person; people per condition and context


def context(rng, cid, split):
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], 4 * PER)
    seqs, qs = [], []
    for ci, cat in enumerate(CATS):
        for x in names[ci * PER:(ci + 1) * PER]:
            if cat in ("replace", "history"):
                v = rng.sample(CITY, K); facts = [CITY_T.format(x=x, v=c) for c in v]
                q = (f"In which city does {x} live?", v[-1], v[:-1]) if cat == "replace" else \
                    (f"In which city did {x} live first, before any move?", v[0], v[1:])
            elif cat == "reinforce":
                c = rng.choice(CITY); facts = [CITY_T.format(x=x, v=c)] * K; q = (f"In which city does {x} live?", c, [])
            else:
                c = rng.choice(CITY); oth = rng.sample(OTHER, K - 1)
                facts = [CITY_T.format(x=x, v=c)] + [f"{x} " + t.format(v=rng.choice(vals)) for t, vals in oth]
                q = (f"In which city does {x} live?", c, [])
            seqs.append(facts); qs.append(dict(q=q[0], gold=q[1], olds=q[2], conflict=cat in ("replace", "history"), cat=cat))
    slots = [i for i, s in enumerate(seqs) for _ in s]; rng.shuffle(slots)   # interleave people, keep each person's order
    nxt = [0] * len(seqs); facts = []
    for i in slots: facts.append(seqs[i][nxt[i]]); nxt[i] += 1
    order = list(range(len(qs))); rng.shuffle(order)
    return dict(id=cid, split=split, facts=facts, qs=[qs[i] for i in order], qs_rm=[])


rng = random.Random(2027)
ctxs = [context(rng, i, "dev") for i in range(2)] + [context(rng, 100 + i, "test") for i in range(20)]
for c in ctxs:                                        # sanity: matched mentions, golds present, history gold = first value
    assert len(c["facts"]) == 4 * PER * K and len(c["qs"]) == 4 * PER
    for q in c["qs"]:
        x = q["q"].split(" does ")[-1].split(" did ")[-1].split(" live")[0]
        mine = [f for f in c["facts"] if f.startswith(x + " ")]; assert len(mine) == K, (x, mine)
        cities = [f.split("city of ")[1][:-1] for f in mine if "city of" in f]
        assert q["gold"] == (cities[0] if q["cat"] in ("history", "add") else cities[-1]), q
json.dump(dict(source="FC-Sel, scripts/fcsel_build.py", seed=2027, K=K, per=PER, contexts=ctxs), open(sys.argv[1], "w"), indent=0)
print(len(ctxs), "contexts;", sum(len(c["qs"]) for c in ctxs if c["split"] == "test"), "test questions")

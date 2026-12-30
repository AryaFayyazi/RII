"""FC-Mix: updates and added facts mixed at a controlled rate (external review of 2026-12-21, weakness W1; PREREGISTRATION RV in docs/rii.md).

Every person has three attributes, each stated once at first: city, employer, language (random order). Each person is then mentioned
exactly three more times, so the number of repeated cues is the same in every condition. Each later mention is either
  update  a new value for one of the three attributes, in the same wording ("X works for the company B.")
  add     a fact about a fourth kind of attribute (sport, instrument or pet; each kind at most once per person)
In a context, exactly round(p * 72) of the 72 later mentions (24 people x 3) are updates, placed at random; p in {0, .25, .5, .75, 1}.
Every person is asked about all three attributes (72 questions), the current value in each case:
  changed  the attribute was updated at least once (gold = its last value; olds = earlier values)
  kept     the attribute was never updated, although its person was mentioned again (gold = its only value)
Facts are numbered and shuffled across people; each person's own facts keep their order. Format = FC-Fresh / FC-Sel (MemoryAgentBench
prompt, substring scoring by scripts/fcfresh_run.py). People are invented; values come from fixed lists (as FC-Sel).
Usage: python scripts/fcmix_build.py OUT.json   (deterministic, seed 2029; 2 dev contexts at p = 0.5, 4 test contexts per p = 20)"""
import json, random, sys

FIRST = ["Amara", "Bennett", "Calla", "Dorian", "Elsa", "Felix", "Greta", "Hector", "Ines", "Jonah", "Kira", "Lionel", "Maren",
         "Nico", "Odile", "Pavel", "Quinn", "Rosa", "Silas", "Tamsin", "Ulric", "Vera", "Wendell", "Xenia", "Yusuf", "Zelda",
         "Anouk", "Bram", "Cosima", "Desmond", "Elio", "Fiora", "Gideon", "Hana", "Ivo", "Juno", "Kasper", "Leona", "Milo",
         "Nadia", "Orrin", "Petra", "Rafael", "Sabine", "Tobias", "Una", "Viggo", "Wilma"]
LAST = ["Achterberg", "Bellweather", "Castellanos", "Drummond", "Eckhart", "Falkenrath", "Gallagher", "Halvorsen", "Iwasaki",
        "Jablonski", "Kettering", "Lindqvist", "Marchetti", "Nakashima", "Oyelaran", "Pemberton", "Quintero", "Rasmussen",
        "Sorensen", "Thackeray", "Uchenna", "Valdivia", "Whitlock", "Yamazaki", "Zielinski", "Abernathy", "Brightwater",
        "Corrigan", "Delacroix", "Esterhazy", "Fairbanks", "Gustafsson", "Hollister", "Ingersoll", "Joubert", "Kowalczyk"]
ATTR = {  # template, question, values
    "city": ("{x} lives in the city of {v}.", "In which city does {x} live?",
             ["Lisbon", "Oslo", "Nairobi", "Kyoto", "Lima", "Tallinn", "Porto", "Dakar", "Hanoi", "Quito", "Bergen", "Krakow", "Seville",
              "Tbilisi", "Valparaiso", "Adelaide", "Calgary", "Marrakesh", "Ljubljana", "Cork", "Gdansk", "Bologna", "Montevideo",
              "Hobart", "Antwerp", "Salzburg", "Busan", "Cusco", "Zanzibar", "Reykjavik", "Riga", "Nantes", "Malmo", "Leipzig"]),
    "employer": ("{x} works for the company {v}.", "For which company does {x} work?",
                 ["Halcyon Labs", "Northwind Freight", "Bluefin Analytics", "Copperleaf Foods", "Granite Peak Energy", "Silverline Media",
                  "Orchard Robotics", "Tidewater Health", "Juniper Textiles", "Redwood Optics", "Saltmarsh Shipping", "Brightforge Steel"]),
    "language": ("{x} speaks the language {v}.", "Which language does {x} speak?",
                 ["Portuguese", "Norwegian", "Swahili", "Japanese", "Estonian", "Polish", "Georgian", "Icelandic", "Hungarian",
                  "Tagalog", "Finnish", "Basque"])}
EXTRA = [("{x} plays the sport {v}.", ["badminton", "water polo", "fencing", "curling", "squash", "lacrosse", "rowing", "handball"]),
         ("{x} plays the instrument {v}.", ["cello", "oboe", "harp", "bassoon", "marimba", "viola", "trombone", "accordion"]),
         ("{x} keeps a pet {v}.", ["parrot", "ferret", "tortoise", "rabbit", "gecko", "hamster", "canary", "goldfish"])]
PEOPLE, LATER, PS = 24, 3, (0.0, 0.25, 0.5, 0.75, 1.0)


def context(rng, cid, split, p):
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], PEOPLE)
    kinds = ["update"] * round(p * PEOPLE * LATER) + ["add"] * (PEOPLE * LATER - round(p * PEOPLE * LATER)); rng.shuffle(kinds)
    seqs, qs = [], []
    for n, x in enumerate(names):
        val = {a: rng.choice(ATTR[a][2]) for a in ATTR}; hist = {a: [val[a]] for a in ATTR}
        order = list(ATTR); rng.shuffle(order); facts = [ATTR[a][0].format(x=x, v=val[a]) for a in order]
        extra = rng.sample(EXTRA, LATER)
        for m in range(LATER):
            if kinds[n * LATER + m] == "update":
                a = rng.choice(list(ATTR)); v = rng.choice([w for w in ATTR[a][2] if w not in hist[a]])
                hist[a].append(v); facts.append(ATTR[a][0].format(x=x, v=v))
            else:
                t, vals = extra.pop(); facts.append(t.format(x=x, v=rng.choice(vals)))
        seqs.append(facts)
        for a in ATTR:
            ch = len(hist[a]) > 1
            qs.append(dict(q=ATTR[a][1].format(x=x), gold=hist[a][-1], olds=hist[a][:-1], conflict=ch, cat="changed" if ch else "kept",
                           attr=a, person_updates=sum(len(h) - 1 for h in hist.values())))
    slots = [i for i, s in enumerate(seqs) for _ in s]; rng.shuffle(slots)
    nxt = [0] * len(seqs); facts = []
    for i in slots: facts.append(seqs[i][nxt[i]]); nxt[i] += 1
    o = list(range(len(qs))); rng.shuffle(o)
    return dict(id=cid, split=split, p=p, facts=facts, qs=[qs[i] for i in o], qs_rm=[])


rng = random.Random(2029)
ctxs = [context(rng, i, "dev", 0.5) for i in range(2)] + [context(rng, 100 + 10 * k + i, "test", p) for k, p in enumerate(PS) for i in range(4)]
for c in ctxs:                                        # sanity: matched mentions, exact update share, golds are the last stated values
    assert len(c["facts"]) == PEOPLE * (3 + LATER) and len(c["qs"]) == PEOPLE * 3
    assert sum(len(q["olds"]) for q in c["qs"]) == round(c["p"] * PEOPLE * LATER)
    for q in c["qs"]:
        x = q["q"].split(" does ")[1].rsplit(" ", 1)[0]
        mine = [f for f in c["facts"] if f.startswith(x + " ")]; assert len(mine) == 3 + LATER, (x, mine)
        t = ATTR[q["attr"]][0].split("{v}")[0].replace("{x}", x); vals = [f[len(t):-1] for f in mine if f.startswith(t)]
        assert vals[-1] == q["gold"] and vals[:-1] == q["olds"], (q, vals)
json.dump(dict(source="FC-Mix, scripts/fcmix_build.py", seed=2029, people=PEOPLE, later=LATER, levels=PS, contexts=ctxs), open(sys.argv[1], "w"), indent=0)
print(len(ctxs), "contexts;", sum(len(c["qs"]) for c in ctxs if c["split"] == "test"), "test questions;",
      {p: sum(q["cat"] == "changed" for c in ctxs if c["split"] == "test" and c["p"] == p for q in c["qs"]) for p in PS}, "changed questions per level")

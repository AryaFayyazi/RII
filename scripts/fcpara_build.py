"""Build FC-para: FC-fresh contexts whose UPDATE facts are paraphrased (written 2026-12-12, before any model saw FC-para;
no model is used here).

For every (relation, subject) slot with more than one fact in a context (a conflict slot), the first fact keeps its MQuAKE
template and every later fact is rewritten with a hand-written paraphrase of the same relation (PARA below): same subject and
object strings, different relation wording, object first or last. Static facts, fact order, questions (MQuAKE question
templates) and golds are unchanged, so each FC-para item is paired with its lexical FC-fresh twin.
Paraphrases avoid the content words of the original relation phrase (checked below); function words may be shared.
Sources: FC-fresh v1 DEV contexts (split "dev", 8 contexts; development only) and FC-fresh v3 (split "test3", 9 contexts).
Output: /path/to/data/upd/fcfresh/fcpara.json (splits "dev" and "test3")."""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from std import fcfresh as FC

PARA = [  # index-aligned with std/fcfresh.REL
    "{o} currently serves as the top leader of the nation {s}.",       # head of state
    "{s}'s cabinet is presently led by {o}.",                           # head of government
    "{s} studied at {o}.",                                              # educated at
    "{s} keeps its main offices in {o}.",                               # headquarters city
    "{s} first aired on {o}.",                                          # original broadcaster
    "{o} manufactured {s}.",                                            # produced by company
    "{s}'s musical genre is {o}.",                                      # type of music
    "{s} performs on the {o}.",                                         # instrument
    "The government of {s} conducts its business in {o}.",              # official language
    "{s}'s seat of government is {o}.",                                 # capital
    "{s} was first made in {o}.",                                       # original language
    "{s} was filmed under the guidance of {o}.",                        # director
    "{o} leads the cabinet of {s}.",                                    # prime minister
    "{o} is a son or daughter of {s}.",                                 # child
    "{o} wrote {s}.",                                                   # author
    "{o} presides over the board of {s}.",                              # chairperson
    "{s} is trained by {o}.",                                           # head coach
    "{s} is run by {o}.",                                               # CEO
    "{s} lies on the landmass of {o}.",                                 # continent
    "{s} lies within the borders of {o}.",                              # country
    "{s} follows the faith of {o}.",                                    # religion
    "{s} is known for playing {o}.",                                    # sport
    "{s} originated in {o}.",                                           # created in country
    "{s} was established in {o}.",                                      # founded in city
    "{o} is the birthplace of {s}.",                                    # born in city
    "{s} passed away in {o}.",                                          # died in city
    "{s} had a job in {o}.",                                            # worked in city
    "{s} was composed in {o}.",                                         # written in language
    "{s} is fluent in {o}.",                                            # speaks language
    "{s}'s role on the field is {o}.",                                  # plays position
    "{s}'s profession is {o}.",                                         # works in field
    "{s} holds the nationality of {o}.",                                # citizen of
    "{o} is the spouse of {s}.",                                        # married to
    "{s} works for {o}.",                                               # employed by
    "{s} is best known for {o}.",                                       # famous for
    "{s} belongs to {o}.",                                              # owned by
    "{o} established {s}.",                                             # founded by
    "{s} is a product of {o}.",                                         # developed by
    "{o} came up with {s}.",                                            # created by
    "{s} was sung by {o}.",                                             # performed by
]
assert len(PARA) == len(FC.REL)
STOP = set("the of in is a an and to by was for on its it his her their which what who where with as at".split())


def content(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and w not in ("s", "o")}


for i, ((rx, _), p) in enumerate(zip(FC.REL, PARA)):                   # no shared content word with the original phrase
    orig = re.sub(r"\(\?P<[so]>\.\+\)", " ", rx.pattern.replace("\\.", "").strip("^$"))
    shared = content(orig) & content(p.replace("{s}", " ").replace("{o}", " "))
    assert not shared, (i, orig, p, shared)

OUT = "/path/to/data/upd/fcfresh/fcpara.json"
assert not os.path.exists(OUT), "fcpara exists; never rebuild"
v1 = json.load(open("/path/to/data/upd/fcfresh/fcfresh_v1.json"))
v3 = json.load(open("/path/to/data/upd/fcfresh/fcfresh_v3.json"))
ctxs, n_para, n_fail = [], 0, 0
for c in [c for c in v1["contexts"] if c["split"] == "dev"] + [c for c in v3["contexts"] if c["split"] == "test3"]:
    seen, facts = set(), []
    for f in c["facts"]:
        p = FC.parse(f)
        if p is None: facts.append(f); continue
        r, s, o = p
        if (r, s) in seen:
            g = PARA[r].format(s=s, o=o); facts.append(g[0].upper() + g[1:]); n_para += 1
            assert FC.parse(facts[-1]) is None or FC.parse(facts[-1])[0] != r
        else: facts.append(f)
        seen.add((r, s))
    ctxs.append(dict(c, facts=facts, src=("fcfresh_v1" if c["split"] == "dev" else "fcfresh_v3")))
json.dump(dict(source="FC-fresh v1 dev + v3 test3, update facts paraphrased (scripts/fcpara_build.py)", para=PARA,
               contexts=ctxs), open(OUT, "w"), indent=0)
print(len(ctxs), "contexts;", n_para, "update facts paraphrased ->", OUT)

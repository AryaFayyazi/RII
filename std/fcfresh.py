"""FC-fresh: new FactConsolidation-style contexts built from MemoryAgentBench's own fact pool (the sh_262k context, which
contains every fact of the smaller contexts). Facts are parsed with the MQuAKE relation templates; questions are
generated with the MQuAKE question templates (validated against the official MAB questions: scripts/fcfresh_check.py).

A context is a contiguous window of the pool (keeps MAB's ordering and entity co-occurrence structure), renumbered
from 1. Within a window, a (relation, subject) slot that has >1 fact is a "conflict" item (gold = the last fact's
object, as in MAB: "the newer fact has larger serial number"); a slot with one fact is a "static" item.
Questions whose (relation, subject) was asked in any official MAB FC context are excluded (no overlap with R1 data)."""
import re

# (fact regex, question template); subject group s, object group o. Order matters (more specific first).
REL = [
    (r"The name of the current head of state in (?P<s>.+) is (?P<o>.+)\.", "What is the name of the current head of state in {}?"),
    (r"The name of the current head of the (?P<s>.+) government is (?P<o>.+)\.", "What is the name of the current head of the {} government?"),
    (r"The univeristy where (?P<s>.+) was educated is (?P<o>.+)\.", "Which university was {} educated at?"),
    (r"The headquarters of (?P<s>.+) is located in the city of (?P<o>.+)\.", "Which city is the headquarter of {} located in?"),
    (r"The origianl broadcaster of (?P<s>.+) is (?P<o>.+)\.", "Who is the original broadcaster of {}?"),
    (r"The company that produced (?P<s>.+) is (?P<o>.+)\.", "Which company is {} produced by?"),
    (r"The type of music that (?P<s>.+) plays is (?P<o>.+)\.", "What type of music does {} play?"),
    (r"The instrument that (?P<s>.+) plays is (?P<o>.+)\.", "What instrument does {} play?"),
    (r"The official language of (?P<s>.+) is (?P<o>.+)\.", "What is the official language of {}?"),
    (r"The capital of (?P<s>.+) is (?P<o>.+)\.", "What is the capital of {}?"),
    (r"The original language of (?P<s>.+) is (?P<o>.+)\.", "What is the original language of {}?"),
    (r"The director of (?P<s>.+) is (?P<o>.+)\.", "Who is the director of {}?"),
    (r"The Prime Minister of (?P<s>.+) is (?P<o>.+)\.", "Who is the Prime Minister of {}?"),
    (r"(?P<s>.+)'s child is (?P<o>.+)\.", "Who is {}'s child?"),
    (r"The author of (?P<s>.+) is (?P<o>.+)\.", "Who is the author of {}?"),
    (r"The chairperson of (?P<s>.+) is (?P<o>.+)\.", "Who is the chairperson of {}?"),
    (r"The head coach of (?P<s>.+) is (?P<o>.+)\.", "Who is the head coach of {}?"),
    (r"The chief executive officer of (?P<s>.+) is (?P<o>.+)\.", "Who is the chief executive officer of {}?"),
    (r"(?P<s>.+) is located in the continent of (?P<o>.+)\.", "Which continent is {} located in?"),
    (r"(?P<s>.+) is located in the country of (?P<o>.+)\.", "Which country is {} located in?"),
    (r"(?P<s>.+) is affiliated with the religion of (?P<o>.+)\.", "Which religion is {} affiliated with?"),
    (r"(?P<s>.+) is associated with the sport of (?P<o>.+)\.", "Which sport is {} associated with?"),
    (r"(?P<s>.+) was created in the country of (?P<o>.+)\.", "Which country was {} created in?"),
    (r"(?P<s>.+) was founded in the city of (?P<o>.+)\.", "Where was {} founded?"),
    (r"(?P<s>.+) was born in the city of (?P<o>.+)\.", "Which city was {} born in?"),
    (r"(?P<s>.+) died in the city of (?P<o>.+)\.", "Which city did {} die in?"),
    (r"(?P<s>.+) worked in the city of (?P<o>.+)\.", "Which city did {} work in?"),
    (r"(?P<s>.+) was written in the language of (?P<o>.+)\.", "Which language was {} written in?"),
    (r"(?P<s>.+) speaks the language of (?P<o>.+)\.", "What language does {} speak?"),
    (r"(?P<s>.+) plays the position of (?P<o>.+)\.", "What position does {} play?"),
    (r"(?P<s>.+) works in the field of (?P<o>.+)\.", "What kind of work does {} do?"),
    (r"(?P<s>.+) is a citizen of (?P<o>.+)\.", "What is the country of citizenship of {}?"),
    (r"(?P<s>.+) is married to (?P<o>.+)\.", "Who is {} married to?"),
    (r"(?P<s>.+) is employed by (?P<o>.+)\.", "Who is the employer of {}?"),
    (r"(?P<s>.+) is famous for (?P<o>.+)\.", "What is {} famous for?"),
    (r"(?P<s>.+) is owned by (?P<o>.+)\.", "Who owns {}?"),
    (r"(?P<s>.+) was founded by (?P<o>.+)\.", "Who founded {}?"),
    (r"(?P<s>.+) was developed by (?P<o>.+)\.", "Who is the developer of {}?"),
    (r"(?P<s>.+) was created by (?P<o>.+)\.", "Who was {} created by?"),
    (r"(?P<s>.+) was performed by (?P<o>.+)\.", "Who performed {}?"),
]
REL = [(re.compile("^" + p + "$"), q) for p, q in REL]


def parse(fact):
    """-> (relation index, subject, object) or None."""
    for i, (rx, _) in enumerate(REL):
        m = rx.match(fact)
        if m: return i, m.group("s"), m.group("o")
    return None


def question(rel, subj):
    return REL[rel][1].format(subj)


def windows(pool, size, start=0):
    """Contiguous, non-overlapping windows of `size` facts from the pool, starting at `start`."""
    return [pool[i:i + size] for i in range(start, len(pool) - size + 1, size)]


def items(window, banned=frozenset()):
    """All askable items of one window: dict(rel, subj, q, gold, conflict, olds, line). banned: set of (rel, subj)."""
    slots = {}
    for n, f in enumerate(window):
        p = parse(f)
        if p is None: continue
        slots.setdefault((p[0], p[1]), []).append((n, p[2]))
    out = []
    for (rel, subj), occ in slots.items():
        if (rel, subj) in banned: continue
        objs = [o for _, o in occ]
        if len(set(objs)) < len(objs): continue          # a repeated identical fact: ambiguous, skip
        out.append(dict(rel=rel, subj=subj, q=question(rel, subj), gold=objs[-1], conflict=len(occ) > 1,
                        olds=objs[:-1], line=occ[-1][0]))
    return out

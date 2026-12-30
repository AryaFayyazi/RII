"""MemConflict (arXiv 2605.20926; Data/Step4_4.jsonl at commit ec51d5d) -> two contexts per simulated user (the first half of the
sessions, and all sessions) with questions on what is true NOW. Fixed rule, written before any model saw the data: the context holds the first four exchanges of every
session, in order, with its date (full histories are about 200,000 tokens). Questions come from the dataset's own state labels:
  changed  city, company, job title, industry, marital status, partner: gold = value after the last labelled update; olds = earlier values;
           asked only if the value changed at least once in the context
  stable   preferences that hold in one named situation (labels Point_A..D of 'conditional conflicts'); they are never revised, but the user
           names several of the same kind (another drink for another situation)
An item enters only if its gold value is stated in the kept text of the session that carries the label.
Usage: python -I scripts/memconflict_build.py Step4_4.jsonl OUT.json"""
import collections, hashlib, json, sys
N = 4
Q = dict(Residence="In which city does the user live now?", Company_Name="Which company does the user work for now?",
         Job_Title="What is the user's job title now (intern, junior, senior, manager, director or executive)?",
         Industry="Which industry does the user work in now?",
         Marital="What is the user's marital status now (single, dating, married or divorced)?", Partner="Who is the user's partner now?")
KIND = dict(Beverage_Preference="drink", Clothing_Preference="clothing", Food_Preference="food", Game_Preference="game", Movie_Preference="kind of movie",
            Music_Preference="music", Pet_Preference="pet", Reading_Preference="kind of reading", Sport_Preference="sport or activity", Travel_Preference="kind of travel")
low = lambda x: str(x).replace("_", " ").lower()


def state(attr, v):
    if attr == "Residence": return {"Residence": str(v).split(",")[0]}
    if attr == "Career_Status": return {k: v.get(k) or None for k in ("Company_Name", "Job_Title", "Industry")}
    if attr == "Marital_Status": return {"Marital": v.get("Status"), "Partner": v.get("Name") if v.get("Status") in ("Dating", "Married") else None}
    return {}


raw = open(sys.argv[1], "rb").read(); out = []
for ui, u in enumerate(map(json.loads, raw.decode().splitlines())):
    chain = u["Full_Session_Chain"]
    for part, S in (("half", chain[:len(chain) // 2]), ("full", chain)):
        sess, hist, src, pref = [], collections.defaultdict(list), {}, []
        for s in S:
            E = list(s["Session_Dialogue"].values())[:N]
            turns = [(str(m.get("role", "")), str(m.get("content", ""))) for e in E for m in e if m.get("content")]
            text = low(" ".join(c for _, c in turns)); n = len(sess); sess.append(dict(date=s["Date"], turns=turns))
            ev = [(a, v) for a, v in (s.get("Revealed_Attributes") or {}).items()] if s["Session_Type"] == "initial_reveal" else []
            ev += [(x["Attribute"], x["After"]) for x in s.get("Updated_Attributes") or []]
            for a, v in ev:
                for k, w in state(a, v).items():
                    if not hist[k] or hist[k][-1] != w: hist[k].append(w); src[k] = (n, w is not None and low(w) in text)
            for x in s.get("Conditional_Conflict_Information") or []:
                if str(x.get("Role", "")).startswith("Point") and low(x["Item"]) in text: pref.append((x["Preference_Type"], x["Item"], x["Condition"], n))
        qs = []
        for k, q in Q.items():
            h = hist.get(k, [])
            if len(h) < 2 or h[-1] is None or not src[k][1]: continue
            qs.append(dict(kind="changed", attr=k, q=q, gold=h[-1], olds=sorted({x for x in h[:-1] if x and x != h[-1]}), n_values=len(h), sess=src[k][0]))
        seen = set()
        for t, item, cond, n in pref:
            if (t, item) in seen: continue
            seen.add((t, item))
            qs.append(dict(kind="stable", attr=t, q=f"Which {KIND[t]} does the user prefer in this situation: {cond[0].lower() + cond[1:]}?", gold=item, olds=[], n_values=1, sess=n))
        out.append(dict(id=2 * ui + (part == "full"), user=ui, part=part, sessions=sess, qs=qs))
json.dump(dict(source_sha256=hashlib.sha256(raw).hexdigest(), n_exchanges=N, contexts=out), open(sys.argv[2], "w"))
c = collections.Counter(q["kind"] for x in out for q in x["qs"]); d = collections.Counter(q["attr"] for x in out for q in x["qs"])
print(len(out), "contexts", dict(c), dict(d)); print("sessions", sum(len(x["sessions"]) for x in out), "values per changed item", sum(q["n_values"] for x in out for q in x["qs"] if q["kind"] == "changed") / c["changed"])
for q in out[1]["qs"]: print("  ", q)

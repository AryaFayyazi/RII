"""PLAN S dev selection (rule fixed in docs/rii.md, commit 8f58da0, before any S data). DEV data only.

Per model (q7: U = ci30d4+frz+csk4; l8: U' = ci30d4+frz) and candidate S (se60, se40, ci30d4+se60, ci30d4+se40), gains vs fbase:
  eligible iff on BOTH models: FC v1 dev conflict gain >= U's - 0.05; PI dev gain >= U's - 0.10;
  FC v1 dev static and re-mention change >= -0.05; HotpotQA dev EM change >= -0.02.
  objective = mean over models of (FC-para dev conflict gain + OAKS DEV 'updated' gain); pick = argmax among eligible.
  GO iff mean over models of (pick's FC-para conflict gain - U's FC-para conflict gain) >= +0.03."""
import json, sys
from collections import defaultdict

O = sys.argv[1] if len(sys.argv) > 1 else "/path/to/results/rii"
GATES = ["ci30d4", "se60", "se40", "ci30d4+se60", "ci30d4+se40"]


def arm(m, g): return f"fg:{g}+frz{'+csk4' if m == 'q7' else ''}:80:src:q"


def fc(m, f):
    acc = defaultdict(lambda: defaultdict(list))
    for r in json.load(open(f"{O}/SD_{f}_{m}.json"))["rows"]:
        kind = "rm" if r["rm"] else ("conflict" if r["conflict"] else "static")
        acc[r["arm"]][kind].append(float(r["ok"]))
    return {a: {k: sum(v) / len(v) for k, v in d.items()} for a, d in acc.items()}


def pi(m):
    acc = defaultdict(list)
    for r in json.load(open(f"{O}/SD_pi_{m}.json"))["rows"]: acc[r["arm"]].append(r["acc"])
    return {a: sum(v) / len(v) for a, v in acc.items()}


def hp(m):
    rows = json.load(open(f"{O}/SD_hp_{m}.json"))["rows"]; arms = [k for k in rows[0] if k.startswith("f")]
    return {a: sum(float(r[a]["ok"]) for r in rows) / len(rows) for a in arms}, len(rows)


def oaks(m):
    rows = [r for r in json.load(open(f"{O}/SD_oaks_{m}.json"))["rows"]]; arms = [k for k in rows[0] if k.startswith("f")]
    out = {}
    for a in arms:
        for cat in ("updated", "first", "cannot"):
            rr = [r for r in rows if r["cat"] == cat]; out.setdefault(a, {})[cat] = sum(r[a]["ok"] for r in rr) / len(rr)
    return out, {cat: sum(r["cat"] == cat for r in rows) for cat in ("updated", "first", "cannot")}


G = {}
for m in ("q7", "l8"):
    fp, fv, p, (h, nh), (oa, no) = fc(m, "fcpara"), fc(m, "fcv1"), pi(m), hp(m), oaks(m)
    b = "fbase"; print(f"\n== {m}  (OAKS DEV n {no}; HotpotQA n {nh})")
    print(f"{'arm':34s} {'para conf':>9s} {'v1 conf':>8s} {'v1 stat':>8s} {'v1 rm':>7s} {'para stat':>9s} {'PI':>6s} {'HP EM':>6s} "
          f"{'OAKS upd':>8s} {'OAKS 1st':>8s} {'OAKS cant':>9s}")
    print(f"{'fbase (absolute)':34s} {fp[b]['conflict']:9.3f} {fv[b]['conflict']:8.3f} {fv[b]['static']:8.3f} {fv[b].get('rm', float('nan')):7.3f} "
          f"{fp[b]['static']:9.3f} {p[b]:6.3f} {h[b]:6.3f} {oa[b]['updated']:8.3f} {oa[b]['first']:8.3f} {oa[b]['cannot']:9.3f}")
    for g in GATES:
        a = arm(m, g)
        G[m, g] = d = dict(para=fp[a]["conflict"] - fp[b]["conflict"], v1=fv[a]["conflict"] - fv[b]["conflict"],
                           stat=fv[a]["static"] - fv[b]["static"], rm=fv[a].get("rm", 0) - fv[b].get("rm", 0),
                           pstat=fp[a]["static"] - fp[b]["static"], pi=p[a] - p[b], hp=h[a] - h[b],
                           upd=oa[a]["updated"] - oa[b]["updated"], first=oa[a]["first"] - oa[b]["first"], cant=oa[a]["cannot"] - oa[b]["cannot"])
        print(f"{a:34s} {d['para']:+9.3f} {d['v1']:+8.3f} {d['stat']:+8.3f} {d['rm']:+7.3f} {d['pstat']:+9.3f} {d['pi']:+6.3f} {d['hp']:+6.3f} "
              f"{d['upd']:+8.3f} {d['first']:+8.3f} {d['cant']:+9.3f}")
print("\n== selection")
best = None
for g in GATES[1:]:
    el = all(G[m, g]["v1"] >= G[m, "ci30d4"]["v1"] - 0.05 and G[m, g]["pi"] >= G[m, "ci30d4"]["pi"] - 0.10 and G[m, g]["stat"] >= -0.05
             and G[m, g]["rm"] >= -0.05 and G[m, g]["hp"] >= -0.02 for m in ("q7", "l8"))
    obj = sum(G[m, g]["para"] + G[m, g]["upd"] for m in ("q7", "l8")) / 2
    print(f"{g:14s} eligible={el} objective={obj:+.3f}")
    if el and (best is None or obj > best[1]): best = (g, obj)
if best is None: print("NO eligible candidate -> S is a negative development result"); sys.exit()
adv = sum(G[m, best[0]]["para"] - G[m, "ci30d4"]["para"] for m in ("q7", "l8")) / 2
print(f"PICK {best[0]} (objective {best[1]:+.3f}); FC-para conflict advantage over U {adv:+.3f}: {'GO' if adv >= 0.03 else 'NO-GO'}")

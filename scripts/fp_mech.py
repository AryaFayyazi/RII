"""PREREG FP secondary mechanism test (written 2026-12-14 while FP jobs ran, BEFORE any FP result was looked at).

Mechanism claim: on paraphrased updates, U's ci gate fires on the repeated SUBJECT name; its targets are the D = 4 tokens after the
earlier mention of the subject. So the old value is inhibited only if, in the ORIGINAL fact template, the object starts within
~4 tokens after the subject: "near" iff at most 3 words lie between {s} and {o} in the original relation template (e.g. "The capital
of S is O": 1 word -> near; "S is married to O": 3 -> near; "S is a citizen of O": 4 -> far; "S was born in the city of O": 6 -> far).
Prediction: conflict gain (U - base) near > far, and far ~ 0. Statistic: pooled over models, gain_near - gain_far, 95% CI by
context-cluster bootstrap within model (B = 10,000, seed 0). Descriptive (secondary, no bar).
With FP_SPLIT=subjtok the groups are: "near" = subject name of >= 2 tokens (model tokenizer, with a leading space), "far" = 1 token.
Second hypothesis (from the DEV trace-by-role diagnostic, scripts/fc_roles.py): a later mention of a multi-token name fires the ci
gate on its first token(s) and inhibits the rest of the EARLIER mention of the name, so retrieval for that entity goes to its latest
mention, wherever the value sits. Prediction: gain(multi-token subject) > gain(single-token subject).
Usage: [FP_SPLIT=subjtok] fp_mech.py FILE::REF::ARM ..."""
import json, os, random, re, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from std import fcfresh as FC

QRX = []
for i, (rx, q) in enumerate(FC.REL):
    pat = rx.pattern.strip("^$"); m = re.search(r"\(\?P<s>\.\+\)(.*)\(\?P<o>\.\+\)", pat)
    between = len(m.group(1).replace("\\", "").split())
    QRX.append((re.compile("^" + re.escape(q).replace("\\{\\}", "(.+)") + "$"), i, between))


def rel_of(question):
    for rx, i, b in QRX:
        if rx.match(question): return i, b
    raise ValueError(question)


SPLIT = os.environ.get("FP_SPLIT", "window")          # window (near/far, as above) | subjtok (subject name: 1 token vs >= 2 tokens)
specs = sys.argv[1:]; models = []
for spec in specs:
    f, ref, arm = spec.split("::"); J = json.load(open(f)); rows = J["rows"]
    if SPLIT == "subjtok":
        from transformers import AutoTokenizer
        TK = AutoTokenizer.from_pretrained(J["args"]["model"])
    R = {(r["ctx"], r["i"]): r for r in rows if r["arm"] == ref and r["conflict"] and not r.get("rm")}
    A = {(r["ctx"], r["i"]): r for r in rows if r["arm"] == arm and r["conflict"] and not r.get("rm")}
    assert set(R) == set(A) and R
    cl = defaultdict(lambda: {"near": [0.0, 0], "far": [0.0, 0]})
    for k in R:
        ri, b = rel_of(R[k]["q"])
        if SPLIT == "subjtok":
            subj = QRX[[x[1] for x in QRX].index(ri)][0].match(R[k]["q"]).group(1)
            g = "near" if len(TK(" " + subj, add_special_tokens=False).input_ids) >= 2 else "far"   # near := multi-token subject
        else: g = "near" if b <= 3 else "far"
        c = cl[k[0]][g]; c[0] += float(A[k]["ok"]) - float(R[k]["ok"]); c[1] += 1
    cl = list(cl.values()); models.append(cl)
    tn = {g: [sum(c[g][0] for c in cl), sum(c[g][1] for c in cl)] for g in ("near", "far")}
    print(f"{spec.split('/')[-1]}: near n={tn['near'][1]} gain={tn['near'][0] / tn['near'][1]:+.3f}; "
          f"far n={tn['far'][1]} gain={tn['far'][0] / tn['far'][1]:+.3f}")


def stat(ms):
    s = {g: [0.0, 0] for g in ("near", "far")}
    for cl in ms:
        for c in cl:
            for g in s: s[g][0] += c[g][0]; s[g][1] += c[g][1]
    return s["near"][0] / s["near"][1], s["far"][0] / s["far"][1]


n_, f_ = stat(models); rng = random.Random(0); bs = []
for _ in range(10000):
    bn, bf = stat([[rng.choice(cl) for _ in cl] for cl in models]); bs.append(bn - bf)
bs.sort()
print(f"POOLED near {n_:+.3f}, far {f_:+.3f}; near - far = {n_ - f_:+.3f}  95% CI [{bs[250]:+.3f}, {bs[9749]:+.3f}]")

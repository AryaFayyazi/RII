"""Proactive-interference (PI-LLM) streams, same format as Wang & Sun 2025 (arXiv 2506.08184, test1 'colon' setup):
instruction, randomly interleaved 'key: value; ' updates (no key twice in a row), question asking for current values."""
import json
import os
import random

DICT = os.environ.get("RII_PI_DICT", "/path/to/data/utf/testing_data/dict_category_double-word_46-400_v1-1.json")


def stream(n_keys, n_updates, seed):
    d = json.load(open(DICT)); rng = random.Random(seed)
    keys = rng.sample(sorted(d), n_keys)
    vals = {k: rng.sample(d[k], n_updates) for k in keys}          # distinct values per key (no replacement)
    order = []
    left = {k: n_updates for k in keys}
    while any(left.values()):
        cand = [k for k in keys if left[k] and (not order or k != order[-1])]
        if not cand: cand = [k for k in keys if left[k]]           # only possible at the very end
        k = rng.choice(cand); order.append(k); left[k] -= 1
    cnt = {k: 0 for k in keys}; parts = []; hist = {k: [] for k in keys}
    for k in order:
        v = vals[k][cnt[k]]; cnt[k] += 1; parts.append(f"{k}: {v}; "); hist[k].append(v)
    ks = ", ".join(keys)
    instr = ("As my secretary, I need you to carefully read a text stream where the values of multiple keys are being "
             f"continuously updated.The {n_keys} keys to track include {ks}. I will ask you to identify the value of each key later.")
    q = (f"What are the current value of each key ({ks}) you are tracking? End your response with: "
         "'The current value of <key> is <value>.'")
    text = f"{instr}\n\n{''.join(parts)}\n\n{q}"
    return dict(text=text, keys=keys, gold={k: hist[k][-1] for k in keys}, hist=hist, seed=seed,
                n_keys=n_keys, n_updates=n_updates)


def score(answer, s):
    """Fraction of keys whose last reported value equals the latest value; also old-value and missing rates."""
    import re
    rep = {}
    for k, v in re.findall(r"[Tt]he current value of (.+?) is (.+?)(?:\.\s|\.$|\n|$)", answer):
        rep[k.strip().strip("'\"").lower()] = v.strip().strip("'\"").rstrip(".").lower()
    ok = old = miss = 0
    for k in s["keys"]:
        v = rep.get(k.lower())
        if v is None: miss += 1
        elif v == s["gold"][k].lower(): ok += 1
        elif v in [x.lower() for x in s["hist"][k][:-1]]: old += 1
    n = len(s["keys"])
    return dict(acc=ok / n, old=old / n, miss=miss / n)

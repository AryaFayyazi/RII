"""Diagnostic (dev streams only): where does RII's inhibition on each key's values come from?
Teacher-forces prompt + the rii answer from a dev result file. The trace is collected from the *unmodified* model, so
it equals the online trace. For each key, at the query position just before the model writes that key's value in its
answer line, reports the inhibition I = Σ_{s<t} abar[s, j] on the first token of the value occurrences (latest, previous,
older, first), split by the region of the retrieving query s: instruction / updates / question / generated answer."""
import argparse, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R
from std import pidata

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--res", required=True); ap.add_argument("--arm", default="rii:20:src"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--U", type=int, default=24); ap.add_argument("--out", required=True)
a = ap.parse_args(); DEV = os.environ.get("DEV", "cuda")
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(DEV).eval()
nH = m.config.num_attention_heads
sc = torch.load(a.heads); flat = sc.flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
rows = {(r["seed"], r["U"], r["arm"]): r for r in json.load(open(a.res))["rows"]}
REG = ["instr", "updates", "question", "answer"]
agg = collections.defaultdict(lambda: collections.defaultdict(list)); out = []
for seed in a.seeds:
    s = pidata.stream(46, a.U, seed); ans = rows[(seed, a.U, a.arm)]["ans"]
    chat = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, tokenize=False)
    full = chat + ans; base = chat.index(s["text"])
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True); ids = torch.tensor([enc.input_ids], device=DEV)
    offs = enc.offset_mapping; starts = [o[0] for o in offs]

    def tok_at(c):   # index of the token containing char c
        import bisect
        return bisect.bisect_right(starts, c) - 1

    t_up = tok_at(base + s["text"].index("\n\n") + 2); t_q = tok_at(base + s["text"].rindex("\n\nWhat are the current")); t_a = tok_at(len(chat))
    # value occurrence positions (first token of each value) in update order
    upd = s["text"][s["text"].index("\n\n") + 2: s["text"].rindex("\n\nWhat are the current")]; c0 = base + s["text"].index("\n\n") + 2
    occ = collections.defaultdict(list); p = 0
    for part in upd.split("; ")[:-1]:
        k, v = part.split(": ", 1); vc = c0 + p + len(k) + 2; occ[k].append((v, tok_at(vc))); p += len(part) + 2
    R.reset(mode="collect", src=src, acc=torch.zeros(1, ids.shape[1], ids.shape[1], device=DEV))
    with torch.no_grad(): m(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    abar = R.REG["acc"][0] / sum(len(v) for v in src.values()); R.reset()
    bounds = [0, t_up, t_q, t_a, ids.shape[1]]
    for k in s["keys"]:
        key_str = f"The current value of {k} is "; ci = full.rfind(key_str)
        if ci < len(chat): continue
        t = tok_at(ci + len(key_str)) - 1            # query position that predicts the value's first token
        rep = ans[ci - len(chat) + len(key_str):].split(".")[0].strip().lower()
        vs = occ[k]; label = {len(vs) - 1: "latest", len(vs) - 2: "prev"}
        for idx, (v, j) in enumerate(vs):
            cat = label.get(idx, "first" if idx == 0 else "older")
            for ri, rn in enumerate(REG):
                lo, hi = bounds[ri], min(bounds[ri + 1], t)
                val = float(abar[lo:hi, j].sum()) if hi > lo else 0.0
                agg[cat][rn].append(val)
            agg[cat]["total"].append(float(abar[:t, j].sum()))
        out.append(dict(seed=seed, key=k, reported=rep, latest=vs[-1][0].lower(), ok=rep == vs[-1][0].lower(),
                        I_latest=float(abar[:t, vs[-1][1]].sum()), I_prev=float(abar[:t, vs[-2][1]].sum()),
                        I_latest_q=float(abar[t_q:t_a, vs[-1][1]].sum()), I_latest_ans=float(abar[t_a:t, vs[-1][1]].sum())))
print("mean inhibition I (sum of retrieval-head attention) on first value token, by retrieving region")
for cat in ["latest", "prev", "older", "first"]:
    print(f"{cat:7s}", " ".join(f"{rn}={sum(agg[cat][rn])/len(agg[cat][rn]):.3f}" for rn in REG + ["total"]), f"n={len(agg[cat]['total'])}")
okv = [o for o in out if o["ok"]]; bad = [o for o in out if not o["ok"]]
for name, g in (("correct", okv), ("wrong", bad)):
    if g: print(name, len(g), {k: round(sum(o[k] for o in g) / len(g), 3) for k in ["I_latest", "I_prev", "I_latest_q", "I_latest_ans"]})
json.dump(dict(rows=out, agg={c: {r: sum(v) / len(v) for r, v in d.items()} for c, d in agg.items()}), open(a.out, "w"))

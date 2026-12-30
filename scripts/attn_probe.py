"""Mechanism illustration (PI DEV seeds only; not a confirmation): where do the retrieval heads look when the model is about to
write a key's value, with and without RII?  For each key, the prompt is teacher-forced with 'The current value of <key> is' and
we read the attention of the top-k induction heads (mean over heads) from the last position, under base and under U (gated
trace from gated_trace over the same sequence with nin = query start, applied as in GPrefix; tests show gated_trace + apply ==
GPrefix). Reports attention mass on the value tokens of the key's latest update vs all its stale updates, and whether the
greedy next token equals the first token of the latest value."""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R, pidata, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--k", type=int, default=16); ap.add_argument("--U", type=int, default=24); ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--gate", default="ci30d4+frz+csk4"); ap.add_argument("--beta", type=float, default=80.0)
ap.add_argument("--nkeys", type=int, default=46); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device).eval()
nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
rows = []
for seed in a.seeds:
    s = pidata.stream(46, a.U, seed)
    for key in s["keys"][:a.nkeys]:
        msgs = [{"role": "user", "content": s["text"]}]
        t = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))
        t += f"The current value of {key} is"
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor([enc["input_ids"]], device=a.device); off = enc["offset_mapping"]
        nin = R.query_start(tok, t, "What are the current value of each key (", ids)
        # value-token spans of every update of this key, located in the templated text
        spans, pos = [], 0
        for v in s["hist"][key]:
            c = t.index(f"{key}: {v}; ", pos); c0 = c + len(key) + 2; c1 = c0 + len(v); pos = c1
            spans.append([i for i, (b, e) in enumerate(off) if b < c1 and e > c0])
        first_latest = tok(" " + s["gold"][key], add_special_tokens=False)["input_ids"][0]
        res = dict(seed=seed, key=key, T=ids.shape[1])
        for arm in ("base", "U"):
            with torch.no_grad():
                if arm == "U":
                    I, If = R.gated_trace(m, ids, src, a.gate, nin=nin)
                    R.reset(mode="apply", beta=a.beta, dst=src, I=I, Ifin=If, probe=src, pout={})
                else:
                    R.reset(probe=src, pout={})
                lg = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1]
                w = torch.cat([R.REG["pout"][l][0] for l in sorted(src)], 0).mean(0)    # [L] mean over probed heads
                R.reset()
            res[arm] = dict(latest=float(w[spans[-1]].sum()), stale=float(sum(w[sp].sum() for sp in spans[:-1])),
                            top1_latest=int(lg.argmax()) == first_latest)
        rows.append(res)
        print(seed, key, {k: res[k] for k in ("base", "U")}, flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"))
for arm in ("base", "U"):
    n = len(rows); f = lambda q: sum(r[arm][q] for r in rows) / n
    print(arm, f"latest={f('latest'):.3f} stale={f('stale'):.3f} top1_latest={f('top1_latest'):.3f} (n={n})")

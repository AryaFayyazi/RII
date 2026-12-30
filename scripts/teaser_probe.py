"""Descriptive re-measurement for the teaser figure (not a test; no decision depends on it).

Same streams, keys, prompt, heads and arms (base, U) as PREREGISTRATION Q (scripts/mech_probe.py, RESULTS Q), but instead of the
two totals (attention on stale values, on the latest value) it records, per probed key:
  upd[i]   mean attention of the 16 source heads at the readout on the value tokens of the key's i-th update (i = 0..U-1)
  pick     which updates' values the greedy next token begins (list of update indices whose value's first token == top token)
  w        (first key of each stream only) the full attention row of the 16 source heads at the readout, all T positions
If --check is given (the logged Q file), every row must reproduce the logged totals: sum(upd[:-1]) == stale, upd[-1] == latest
(tolerance 2e-3) and the same top-1 outcome; the script aborts otherwise.
Usage: python scripts/teaser_probe.py --model M --heads H --seeds 800 ... --nkeys 16 --out OUT.json [--check Q_q7.json]"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, pidata, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--k", type=int, default=16); ap.add_argument("--U", type=int, default=24); ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--gate", default="ci30d4+frz+csk4"); ap.add_argument("--beta", type=float, default=80.0)
ap.add_argument("--nkeys", type=int, default=16); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
ap.add_argument("--check", default=None)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device).eval()
dev = m.get_input_embeddings().weight.device
nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
LOG = {(r["seed"], r["key"]): r for r in json.load(open(a.check))["rows"]} if a.check else None
rows = []


def first_tok(v): return tok(" " + v, add_special_tokens=False)["input_ids"][0]


def all_spans(t, s, off):   # identical to mech_probe.all_spans
    st = np.array([b for b, e in off]); en = np.array([e for b, e in off]); out = {}
    for k in s["keys"]:
        L, pos = [], 0
        for v in s["hist"][k]:
            pat = f"{k}: {v}; "; c = t.index(pat, pos)
            while t[c - 2:c] not in ("; ", "\n\n"): c = t.index(pat, c + 1)
            c0 = c + len(k) + 2; c1 = c0 + len(v); pos = c1
            L.append((int(np.nonzero(en > c)[0][0]), np.nonzero((st < c1) & (en > c0))[0].tolist()))
        out[k] = L
    return out


for seed in a.seeds:
    s = pidata.stream(46, a.U, seed)
    for j, key in enumerate(s["keys"][:a.nkeys]):
        msgs = [{"role": "user", "content": s["text"]}]
        t = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))
        t += f"The current value of {key} is"
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor([enc["input_ids"]], device=dev); off = enc["offset_mapping"]; T = ids.shape[1]
        nin = R.query_start(tok, t, "What are the current value of each key (", ids)
        AS = all_spans(t, s, off); spans = [sp for _, sp in AS[key]]
        firsts = [first_tok(v) for v in s["hist"][key]]
        lat = firsts[-1]; stale_set = set(firsts[:-1])
        res = dict(seed=seed, key=key, T=T, ambiguous=lat in stale_set, hist=s["hist"][key],
                   upd_pos=[int(sp[0]) for sp in spans], key_pos=[int(r0) for r0, _ in AS[key]], nin=int(nin))
        for arm in ("base", "U"):
            with torch.no_grad():
                if arm == "U":
                    I, If = R.gated_trace(m, ids, src, a.gate, nin=nin)
                    R.reset(mode="apply", beta=a.beta, dst=R.dst_spec("src", src, nH), I=I, Ifin=If, probe=src, pout={})
                else:
                    R.reset(probe=src, pout={})
                lg = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1].float()
                w = torch.cat([R.REG["pout"][l][0] for l in sorted(src)], 0).mean(0).float()
                R.reset()
            top = int(lg.argmax())
            res[arm] = dict(upd=[float(w[sp].sum()) for sp in spans], pick=[i for i, f in enumerate(firsts) if f == top],
                            top1_latest=top == lat, top1_stale=top in stale_set and top != lat)
            if j == 0: res[arm]["w"] = [round(float(x), 6) for x in w.cpu()]
            if LOG is not None:
                g = LOG[(seed, key)][arm]; mine_st = sum(res[arm]["upd"][:-1]); mine_la = res[arm]["upd"][-1]
                ok = abs(mine_st - g["stale"]) < 2e-3 and abs(mine_la - g["latest"]) < 2e-3 and g["top1_latest"] == res[arm]["top1_latest"]
                print("CHECK", seed, key, arm, "OK" if ok else "MISMATCH", round(mine_st, 4), round(g["stale"], 4), round(mine_la, 4),
                      round(g["latest"], 4), flush=True)
                assert ok, (seed, key, arm)
        rows.append(res)
        print(seed, key, {k: (np.round(res[k]["upd"], 3).tolist(), res[k]["pick"]) for k in ("base", "U")}, flush=True)
    json.dump(dict(args=vars(a), src={str(k): v for k, v in src.items()}, rows=rows), open(a.out, "w"))
print("done", len(rows))

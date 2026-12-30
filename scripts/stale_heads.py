"""P26 (dev): score every attention head by how much it carries the stale-value retrieval at the readout of a synthetic PI stream.
For each probed key the prompt is teacher-forced with 'The current value of <key> is' (as in mech_probe.py) and, for every head,
we record the attention mass from the last position onto the key's stale value tokens. Score = mean over queries.
Synthetic streams only (pidata, seeds given on the command line; P26 uses 20-24, never used elsewhere); no task data, no labels
beyond the generator's own key/value positions. Output: a [layers, heads] tensor usable as --heads (top-k by score)."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, pidata, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--U", type=int, default=24)
ap.add_argument("--seeds", type=int, nargs="+", required=True); ap.add_argument("--nkeys", type=int, default=8)
ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device).eval()
cfg = m.config.get_text_config(); nL, nH = cfg.num_hidden_layers, cfg.num_attention_heads
S = torch.zeros(nL, nH); Lt = torch.zeros(nL, nH); n = 0
for seed in a.seeds:
    s = pidata.stream(46, a.U, seed)
    for key in s["keys"][:a.nkeys]:
        t = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, tokenize=False,
                                    **VAR.tmpl_kwargs(tok, 0)) + f"The current value of {key} is"
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True); off = enc["offset_mapping"]
        st = np.array([b for b, e in off]); en = np.array([e for b, e in off])
        spans, pos = [], 0
        for v in s["hist"][key]:
            pat = f"{key}: {v}; "; c = t.index(pat, pos)
            while t[c - 2:c] not in ("; ", "\n\n"): c = t.index(pat, c + 1)
            c0 = c + len(key) + 2; c1 = c0 + len(v); pos = c1
            spans.append(np.nonzero((st < c1) & (en > c0))[0].tolist())
        stale = sorted({i for sp in spans[:-1] for i in sp}); lat = spans[-1]
        ids = torch.tensor([enc["input_ids"]], device=a.device)
        R.reset(probe={l: list(range(nH)) for l in range(nL)}, pout={})
        with torch.no_grad(): m(input_ids=ids, attention_mask=torch.ones_like(ids))
        for l in range(nL):
            w = R.REG["pout"][l][0]                     # [H, L]
            S[l] += w[:, stale].sum(-1); Lt[l] += w[:, lat].sum(-1)
        R.reset(); n += 1
        print(seed, key, flush=True)
S /= n; Lt /= n
torch.save(S, a.out); torch.save(dict(stale=S, latest=Lt, n=n, seeds=a.seeds), a.out.replace(".pt", "_full.pt"))
top = S.flatten().argsort(descending=True)[:16]
print("top16 (layer, head, stale, latest):", [(int(i) // nH, int(i) % nH, round(float(S.flatten()[i]), 3), round(float(Lt.flatten()[i]), 3)) for i in top])

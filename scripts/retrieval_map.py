"""Descriptive measurement for the teaser figure, panel (a) (not a test; no decision depends on it): what does each mention of a
key retrieve while the context is being read?

Same streams, keys, prompt and heads as PREREGISTRATION Q / scripts/teaser_probe.py (Qwen2.5-7B, PI streams 800-807, 24 updates,
16 keys per stream). The reading pass does not depend on the queried key, so one unmodified forward per stream suffices. Recorded per
key (i, j = update indices, 0-based):
  R[j][i]  attention mass from mention j of the key (its tokens up to the one before the value, i.e. the positions that predict the
           value; summed) to the value tokens of update i, mean over the 16 retrieval heads, before the ci gate
  G[j][i]  the same entries of the gated trace (ci30d4+frz+csk4) that RII accumulates
  F[i]     final trace on the value tokens of update i (mean over its tokens): what beta multiplies at the readout
  base[i]  (first key of each stream only: the probed prompt) attention of the readout on the value of update i, for the check
CPU, float32, one layer in memory at a time (weights are read from safetensors just before each layer and freed after it). The logged
runs used bfloat16 on GPU; --check compares base[] with TP_q7.json and prints the largest deviation (asserted < --tol).
Usage: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python scripts/retrieval_map.py --model M --heads H --seeds 800 ... --out F --check TP"""
import argparse, glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from std import rif as R, pidata, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--k", type=int, default=16); ap.add_argument("--U", type=int, default=24)
ap.add_argument("--seeds", type=int, nargs="+", required=True); ap.add_argument("--gate", default="ci30d4+frz+csk4")
ap.add_argument("--nkeys", type=int, default=16); ap.add_argument("--out", required=True); ap.add_argument("--check", default=None)
ap.add_argument("--tol", type=float, default=0.03)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model); cfg = AutoConfig.from_pretrained(a.model)
idx = {}
for f in sorted(glob.glob(os.path.join(a.model, "*.safetensors"))):
    h = safe_open(f, "pt")
    for k in h.keys(): idx[k] = f
get = lambda k: safe_open(idx[k], "pt").get_tensor(k).float()
with torch.device("meta"): m = AutoModelForCausalLM.from_config(cfg, attn_implementation="rif", dtype=torch.float32)
m.eval(); T0 = time.time()


def load(mod, prefix):
    for n, p in list(mod.named_parameters()):
        o = mod; *path, last = n.split(".")
        for q in path: o = getattr(o, q)
        setattr(o, last, torch.nn.Parameter(get(f"{prefix}.{n}"), requires_grad=False))


def free(mod): mod.to("meta")


for nm in ("embed_tokens", "norm"): load(getattr(m.model, nm), f"model.{nm}")
if cfg.tie_word_embeddings: m.lm_head.weight = m.model.embed_tokens.weight
else: load(m.lm_head, "lm_head")
m.model.rotary_emb = type(m.model.rotary_emb)(cfg)                        # real (non-meta) inverse frequencies
for i, L in enumerate(m.model.layers):
    L.register_forward_pre_hook(lambda mod, ar, i=i: load(mod, f"model.layers.{i}"))
    L.register_forward_hook(lambda mod, ar, out, i=i: (free(mod), print(f"  layer {i} {time.time() - T0:.0f}s", flush=True))[0] and None)
nH = cfg.num_attention_heads; src = {}
for i in torch.load(a.heads).flatten().argsort(descending=True)[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
TP = json.load(open(a.check)) if a.check else None
if TP: assert {str(k): v for k, v in src.items()} == TP["src"], "different heads"
LOG = {(r["seed"], r["key"]): r for r in TP["rows"]} if TP else {}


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


# keep the raw (ungated) retrieval rows as well: gated_trace frees them after gating in place
RAW = {}; _gate = R._gate_rows
def gate_keep(acc, *ar, **kw): RAW["acc"] = acc.clone(); return _gate(acc, *ar, **kw)
R._gate_rows = gate_keep; _place = R._place_rows
def place_keep(acc, *ar, **kw): RAW["acc"] = acc.clone(); return _place(acc, *ar, **kw)
R._place_rows = place_keep
_reset = R.reset
def reset_keep(**kw):
    if not kw and R.REG["acc"] is not None: RAW["last"] = R.REG["acc"][0, -1].clone() / a.k       # readout row (before it is zeroed)
    _reset(**kw)
R.reset = reset_keep
rows = []
for seed in a.seeds:
    s = pidata.stream(46, a.U, seed); key0 = s["keys"][0]
    t = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))
    t += f"The current value of {key0} is"
    enc = tok(t, add_special_tokens=False, return_offsets_mapping=True); ids = torch.tensor([enc["input_ids"]]); T = ids.shape[1]
    nin = R.query_start(tok, t, "What are the current value of each key (", ids); AS = all_spans(t, s, enc["offset_mapping"])
    with torch.no_grad(): I, If = R.gated_trace(m, ids, src, a.gate, nin=nin)
    raw = RAW["acc"][0]; I = I[0]; If = If[0]
    for j0, key in enumerate(s["keys"][:a.nkeys]):
        sp = AS[key]; n = len(sp); Rm = np.zeros((n, n)); Gm = np.zeros((n, n))
        for j, (c, vj) in enumerate(sp):
            q0, q1 = c, vj[0]                                                 # key tokens .. token before the value
            for i in range(j):
                vi = sp[i][1]; Rm[j, i] = float(raw[q0:q1][:, vi].sum()); Gm[j, i] = float((I[q1][vi] - I[q0][vi]).sum())
        r = dict(seed=seed, key=key, T=T, nin=int(nin), val_pos=[int(v[0]) for _, v in sp], key_pos=[c for c, _ in sp],
                 R=np.round(Rm, 6).tolist(), G=np.round(Gm, 6).tolist(), F=[float(If[v].mean()) for _, v in sp])
        if j0 == 0:
            r["base"] = [float(RAW["last"][v].sum()) for _, v in sp]
            if (seed, key) in LOG:
                g = LOG[(seed, key)]["base"]["upd"]; d = max(abs(x - y) for x, y in zip(r["base"], g))
                assert LOG[(seed, key)]["upd_pos"] == r["val_pos"], "positions differ"
                print("CHECK", seed, key, f"max |fp32 cpu - bf16 gpu| over 24 updates = {d:.4f}", "OK" if d < a.tol else "MISMATCH", flush=True)
                assert d < a.tol
        rows.append(r)
    json.dump(dict(args=vars(a), src={str(k): v for k, v in src.items()}, rows=rows), open(a.out, "w"))
    print("seed", seed, f"{time.time() - T0:.0f}s", flush=True)
print("done", len(rows))

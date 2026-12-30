"""Diagnostic (PI dev seeds only): where does the final inhibition beta*I land? For each arm, the trace at the end of the prompt
(Prefix/GPrefix .Ifin) is split by token role in the update stream (key name / ':' / value / separator) and by whether the
update is the key's latest one. Tests the hypothesis that cue-window gates inhibit key names at their latest occurrence
(the window after a matched cue runs past the value into the next key), which would make keys unfindable."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R
from std import pidata

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--k", type=int, default=16); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--arms", required=True); ap.add_argument("--device", default="cuda"); a = ap.parse_args(); DEV = a.device
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(DEV).eval()
nH = m.config.num_attention_heads; sc = torch.load(a.heads); flat = sc.flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
torch.set_grad_enabled(False)
ROLE = ["key", "colon", "value", "sep"]
for seed in a.seeds:
    s = pidata.stream(46, 24, seed)
    full = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, tokenize=False)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    ids = enc.input_ids.to(DEV); offs = enc.offset_mapping[0].tolist(); T = ids.shape[1]
    st = full.index(s["text"]); s0 = st + s["text"].index("\n\n") + 2; s1 = st + s["text"].rindex("\n\n")
    body = full[s0:s1]; parts = body.split("; "); parts = [p for p in parts if p.strip()]
    seen = {k: 0 for k in s["keys"]}; pos = s0; role = [-1] * T; latest = [0] * T; ti = 0
    for part in parts:
        k, v = part.split(": ", 1); cs = full.index(part, pos); colon = cs + len(k); ce = cs + len(part); seen[k] += 1
        lt = int(seen[k] == 24); pos = ce
        while ti < T and offs[ti][1] <= cs: ti += 1
        t = ti
        while t < T and offs[t][0] < ce + 2:
            b = offs[t][0]; role[t] = 0 if b < colon else (1 if b < colon + 1 else (2 if b < ce else 3)); latest[t] = lt; t += 1
    role = torch.tensor(role, device=DEV); latest = torch.tensor(latest, device=DEV)
    for arm in a.arms.split(","):
        p = arm.split(":")
        if p[0] == "g": P = R.GPrefix(m, ids[:, :-1], dict(src=src, beta=float(p[2]), dst=src, gate=p[1])); beta = float(p[2])
        else: P = R.Prefix(m, ids[:, :-1], dict(src=src, beta=float(p[1]), dst=src)); beta = float(p[1])
        I = beta * P.Ifin[0].float(); n = I.shape[0]; rr = role[:n]; ll = latest[:n]
        out = []
        for ro in range(4):
            for lt in (1, 0):
                msk = (rr == ro) & (ll == lt)
                out.append(f"{ROLE[ro]}{'L' if lt else 'S'}={float(I[msk].mean()) if msk.any() else 0:7.2f}")
        print(f"seed {seed} {arm:22s} " + " ".join(out) + f" sink={float(I[:4].max()):9.1f}", flush=True)
        del P; torch.cuda.empty_cache()

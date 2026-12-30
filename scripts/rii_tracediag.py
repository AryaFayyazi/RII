"""Diagnostic (PI dev seeds only): which part of the RII trace separates stale values from latest values?
Prefill only, sink positions excluded (nosink). Target tokens: the ':' token and value tokens of every 'key: value; '
update; stale = not the key's latest update. The trace each target receives (sum over query rows s of the mean src-head
attention abar[s, j]) is split by the region of the query row (instruction / stream / question) and by the cue-match level
of (s, j): cueM(s, j) = x_{s-k} == x_{j-1-k} for all k < M (M = 0 means no match even at k = 0).
Prints mean trace per stale token, per latest token, and the stale-minus-latest difference for each cell."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R
from std import pidata

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--k", type=int, default=16); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--nosink", type=int, default=4); ap.add_argument("--device", default="cuda"); a = ap.parse_args(); DEV = a.device
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(DEV).eval()
nH = m.config.num_attention_heads; sc = torch.load(a.heads); flat = sc.flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
nsrc = sum(len(v) for v in src.values()); R.REG["nosink"] = a.nosink
REG_NAMES = ["instr", "stream", "question"]; CUE = ["cue0", "cue1", "cue2", "cue3+"]
tot = {}; torch.set_grad_enabled(False)
for seed in a.seeds:
    s = pidata.stream(46, 24, seed)
    full = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, tokenize=False)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    ids = enc.input_ids.to(DEV); offs = enc.offset_mapping[0].tolist(); T = ids.shape[1]; x = ids[0]
    st = full.index(s["text"]); s0 = st + s["text"].index("\n\n") + 2; s1 = st + s["text"].rindex("\n\n")
    # update spans
    seen = {k: 0 for k in s["keys"]}; pos = s0; spans = []; kspans = []
    order_text = full[s0:s1]
    for part in order_text.split("; ")[:-1] if order_text.endswith("; ") else order_text.split("; "):
        k, v = part.split(": ", 1); cs = full.index(part, pos); colon = cs + len(k); ce = cs + len(part)
        seen[k] += 1; latest = seen[k] == 24; spans.append((colon, ce, latest)); pos = ce; kspans.append((cs, colon, ce, s["keys"].index(k)))
    stale, new = [], []
    for colon, ce, latest in spans:
        tt = [t for t, (b, e) in enumerate(offs) if b < ce and e > colon]
        (new if latest else stale).extend(tt)
    tokkey = [-1] * T; role = [3] * T                     # role: 0 key, 1 colon, 2 value, 3 other/separator
    ti = 0
    for cs, colon, ce, ki in kspans:
        while ti < T and offs[ti][1] <= cs: ti += 1
        t = ti
        while t < T and offs[t][0] < ce:
            b = offs[t][0]; tokkey[t] = ki; role[t] = 0 if b < colon else (1 if b < colon + 1 else 2); t += 1
    tokkey = torch.tensor(tokkey, device=DEV); role = torch.tensor(role, device=DEV)
    rowreg = torch.tensor([0 if b < s0 else (1 if b < s1 else 2) for b, _ in offs], device=DEV)
    R.reset(mode="collect", src=src, acc=torch.zeros(1, T, T, device=DEV))
    m(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    abar = R.REG["acc"][0] / nsrc; R.reset()
    for name, J in (("stale", stale), ("latest", new)):
        J = torch.tensor(J, device=DEV); A = abar[:, J]                       # [T, |J|]
        cue = torch.zeros(T, len(J), dtype=torch.long, device=DEV); alive = torch.ones_like(cue, dtype=torch.bool)
        for kk in range(3):
            sr = torch.arange(T, device=DEV)[:, None] - kk; jr = J[None, :] - 1 - kk
            ok = (sr >= 0) & (jr >= 0)
            match = ok & (x[sr.clamp_min(0)] == x[jr.clamp_min(0)])
            alive = alive & match; cue += alive.long()
        slot = torch.zeros_like(cue); alive = torch.ones_like(cue, dtype=torch.bool)   # slot: x_{s-1-k} == x_{j-1-k}
        for kk in range(3):
            sr = torch.arange(T, device=DEV)[:, None] - 1 - kk; jr = J[None, :] - 1 - kk
            ok = (sr >= 0) & (jr >= 0)
            alive = alive & ok & (x[sr.clamp_min(0)] == x[jr.clamp_min(0)]); slot += alive.long()
        for M in (2, 3):                                    # cue-window gate cwM,D: j within D tokens after an earlier
            for Dw in (1, 2, 4, 8):                         # occurrence of the M-gram ending at s
                g = torch.zeros_like(cue, dtype=torch.bool)
                for d in range(Dw):
                    al = torch.ones_like(g)
                    for kk in range(M):
                        sr = torch.arange(T, device=DEV)[:, None] - kk; jr = J[None, :] - 1 - d - kk
                        al = al & (sr >= 0) & (jr >= 0) & (x[sr.clamp_min(0)] == x[jr.clamp_min(0)])
                    g = g | al
                key = ("CW", name, M, Dw); tot[key] = tot.get(key, 0.0) + float((A * g).sum()) / len(J)
        same = (tokkey[:, None] == tokkey[J][None, :]) & (tokkey[:, None] >= 0)
        for ro in range(4):
            for sk in range(2):
                for sl in range(4):
                    msk = (rowreg[:, None] == 1) & (role[:, None] == ro) & (same == bool(sk)) & (slot == sl)
                    key = ("B", name, ro, sk, sl); tot[key] = tot.get(key, 0.0) + float((A * msk).sum()) / len(J)
        for r in range(3):
            for c in range(4):
                msk = (rowreg[:, None] == r) & (cue == c)
                key = (name, r, c); tot[key] = tot.get(key, 0.0) + float((A * msk).sum()) / len(J)
    print(f"seed {seed}: T={T} stale tokens {len(stale)} latest tokens {len(new)}", flush=True)
n = len(a.seeds)
print(f"mean trace per target token (avg over seeds), nosink={a.nosink}; rows: query region, cols: cue level")
for r in range(3):
    for c in range(4):
        sv, lv = tot[("stale", r, c)] / n, tot[("latest", r, c)] / n
        print(f"{REG_NAMES[r]:9s} {CUE[c]:6s} stale={sv:8.4f} latest={lv:8.4f} diff={sv - lv:+8.4f}")
print("stream rows by role of query s x same-key(s, j) x slot level (x_{s-1-k} == x_{j-1-k}); only cells with |value| > 0.002")
for ro in range(4):
    for sk in range(2):
        for sl in range(4):
            sv, lv = tot[("B", "stale", ro, sk, sl)] / n, tot[("B", "latest", ro, sk, sl)] / n
            if max(abs(sv), abs(lv)) > 0.002:
                print(f"s={['key','colon','value','other'][ro]:6s} samekey={sk} slot{sl}{'+' if sl == 3 else ' '} stale={sv:8.4f} latest={lv:8.4f} diff={sv - lv:+8.4f}")
print("cue-window gate coverage (all rows): trace kept by gate cwM,D")
for M in (2, 3):
    for Dw in (1, 2, 4, 8):
        sv, lv = tot[("CW", "stale", M, Dw)] / n, tot[("CW", "latest", M, Dw)] / n
        print(f"cw{M},{Dw}  stale={sv:8.4f} latest={lv:8.4f} diff={sv - lv:+8.4f}")
sv = sum(v for k, v in tot.items() if k[0] in ("stale",)) / n; lv = sum(v for k, v in tot.items() if k[0] in ("latest",)) / n
print(f"TOTAL stale={sv:.4f} latest={lv:.4f} diff={sv - lv:+.4f}")

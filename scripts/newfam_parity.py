"""Criterion (2) of scripts/newfam_gate.py on ONE GPU when the stock attention does not fit in memory next to the weights (gpt-oss-20b: 64 heads,
6,273 tokens). Same model, dev context, prompt and comparison as scripts/newfam_smoke.py; layers wait in CPU memory and visit the GPU one at a time,
for both attentions alike. Two comparisons of our attention (mechanism off) with the stock eager attention:
  vs_eager       deployment dtype (bf16). Eager also computes its scores in bf16, so rounding alone lowers the agreement.
  vs_eager_fp32  the same weights in float32: rounding is negligible, so this tests whether the code computes the same function.
Adds both to the result file of the check."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std import rif as R, newfam as N
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--data", default="/path/to/data/upd/fcfresh/fcfresh_v1.json"); ap.add_argument("--device", default="cuda"); ap.add_argument("--nfacts", type=int, default=0)
a = ap.parse_args(); tok = N.AutoTokenizer.from_pretrained(a.model); cuda = a.device == "cuda"
m = N.AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").eval(); tc = m.config.get_text_config(); DT = [torch.bfloat16]
BB = getattr(m.model, "language_model", m.model)                     # text part of a multimodal model
for l in BB.layers:
    l.register_forward_pre_hook(lambda mod, x: (mod.to(a.device, DT[0]), None)[1]); l.register_forward_hook(lambda mod, x, y: (mod.to("cpu", torch.bfloat16), None)[1])
c = [c for c in json.load(open(a.data))["contexts"] if c["split"] == "dev"][0]
Q = "\n\nThe facts are numbered; a larger number means a newer fact. Using only these facts, answer with a short phrase only.\nQuestion: "


def ids_of(nf):
    ctx = "\n".join(f"{n + 1}. {f}" for n, f in enumerate(c["facts"][:nf or None]))
    i = tok.apply_chat_template([{"role": "user", "content": ctx + Q + c["qs"][0]["q"]}], add_generation_prompt=True, return_tensors="pt", direct=True)
    return (i if torch.is_tensor(i) else i["input_ids"]).to(a.device)


def compare(dt, nf):
    DT[0] = dt; ids = ids_of(nf); out = {}; lm = R._lmh(m)
    for mod in (BB.embed_tokens, BB.norm, BB.rotary_emb, m.get_output_embeddings()): mod.to(a.device)
    for mod in (BB.embed_tokens, BB.norm, m.get_output_embeddings()): mod.to(dt)
    for name in ("rif", "eager"):
        for g in {id(m.config): m.config, id(tc): tc}.values(): g._attn_implementation = name
        R.reset(chunk=256)
        if cuda: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        out[name] = m.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        assert out[name].dtype == dt
        print(dt, name, "T", ids.shape[1], "peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 1) if cuda else "-", flush=True)
    same = []; gap = []
    for s in range(0, ids.shape[1], 256):
        p, q = (torch.softmax(lm(out[k][:, s:s + 256]).float(), -1)[0] for k in ("rif", "eager")); same.append((p.argmax(-1) == q.argmax(-1)).float()); gap.append((p - q).abs().amax(-1))
    return dict(agree=float(torch.cat(same).mean()), gap_mean=float(torch.cat(gap).mean()), gap_max=float(torch.cat(gap).max()), T=ids.shape[1])


n = len(c["facts"])
with torch.no_grad():
    for key, dt, sizes in (("vs_eager", torch.bfloat16, [a.nfacts or n]), ("vs_eager_fp32", torch.float32, [a.nfacts] if a.nfacts else [n, n * 3 // 4, n // 2])):
        r = None
        for nf in sizes:                                             # float32 eager may not fit at full length: then the longest of 3/4 and 1/2
            try: r = compare(dt, nf); break
            except torch.cuda.OutOfMemoryError: print(key, "out of memory with", nf, "facts", flush=True)
            for l in BB.layers: l.to("cpu", torch.bfloat16)
        if r: d = json.load(open(a.out)); d[key] = r; json.dump(d, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out); print(key, r, flush=True)
print("PARITY_DONE")

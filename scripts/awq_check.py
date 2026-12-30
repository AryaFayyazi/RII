"""Engineering checks for the AWQ 70B path (std/awq_load.py), run on 2 GPUs before any 70B data:
 1. vLLM awq_dequantize == pure-torch dequant_ref (2 layers); AWQLinear (both kernel paths) vs x @ dequant_ref.
 2. Mechanism-off control: rif backend in 'off' mode vs stock SDPA on the same AWQ model: max |logit diff| on a 300-token prompt
    and identical 64-token greedy continuations.
 3. Sanity: greedy answers to 3 factual questions.
Prints PASS/FAIL per check; exits non-zero on failure."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoTokenizer
from std import rif as R
from std.awq_load import load_awq_llama, dequant_ref, AWQLinear
P = sys.argv[1]
tok = AutoTokenizer.from_pretrained(P); m = load_awq_llama(P, attn="rif"); ok = True
from vllm import _custom_ops as ops
for li, n in ((0, "self_attn.q_proj"), (len(m.model.layers) - 1, "mlp.down_proj")):
    mod = m.model.layers[li].get_submodule(n); assert isinstance(mod, AWQLinear)
    Wv = ops.awq_dequantize(mod.qweight, mod.scales, mod.qzeros, 0, 0, 0).float(); Wr = dequant_ref(mod.qweight, mod.qzeros, mod.scales).float()
    e1 = float((Wv - Wr).abs().max())
    for M in (4, 300):
        x = torch.randn(M, mod.in_features, device=mod.qweight.device, dtype=torch.bfloat16)
        y = mod(x).float(); yr = (x.float() @ Wr) + (mod.bias.float() if mod.bias is not None else 0)   # reference incl. bias
        e = float((y - yr).norm() / yr.norm()); good = e < 1e-2
        print(f"[1] layer {li} {n} M={M}: dequant max|diff| {e1:.2e}; rel err vs ref {e:.2e} {'PASS' if good and e1 < 1e-2 else 'FAIL'}")
        ok &= good and e1 < 1e-2
msgs = [{"role": "user", "content": "Summarize the history of the Roman Empire in detail, covering its founding, expansion, crises and fall. " * 6}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
ids = (ids if torch.is_tensor(ids) else ids["input_ids"]).to("cuda:0")


def greedy(n):
    x = ids; out = []
    with torch.no_grad():
        for _ in range(n):
            t = int(m(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, -1].argmax()); out.append(t)
            x = torch.cat([x, torch.tensor([[t]], device=x.device)], 1)
    return out


with torch.no_grad():
    R.reset(); la = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float().cpu(); ga = greedy(64)
    m.config._attn_implementation = "sdpa"
    for l in m.model.layers: l.self_attn.config._attn_implementation = "sdpa"
    lb = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float().cpu(); gb = greedy(64)
    m.config._attn_implementation = "rif"
    for l in m.model.layers: l.self_attn.config._attn_implementation = "rif"
d = float((la - lb).abs().max()); same = ga == gb; agree = sum(x == y for x, y in zip(ga, gb))
print(f"[2] T={ids.shape[1]} max|logit diff| rif-off vs sdpa {d:.3f}; greedy 64 identical: {same} ({agree}/64) {'PASS' if same else 'FAIL'}")
ok &= same
print("    continuation:", repr(tok.decode(ga)[:200]))
for q in ("What is the capital of Australia? Answer in one word.", "Who wrote 'Pride and Prejudice'? Answer with the name only.",
          "What is 17 * 23? Answer with the number only."):
    x = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt")
    x = (x if torch.is_tensor(x) else x["input_ids"]).to("cuda:0"); out = []
    with torch.no_grad():
        for _ in range(12):
            t = int(m(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, -1].argmax())
            if t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"), tok.convert_tokens_to_ids("<|im_end|>")): break
            out.append(t); x = torch.cat([x, torch.tensor([[t]], device=x.device)], 1)
    print("[3]", q, "->", repr(tok.decode(out)))
# 4. Biases (Qwen2 q/k/v) loaded, finite and not all zero; perplexity sanity on natural text (catches wrong bias / weight wiring,
#    which check 2 cannot because both backends share the AWQ layers).
nb = 0; ok4 = True
for l in m.model.layers:
    for n in ("q_proj", "k_proj", "v_proj"):
        b = getattr(l.self_attn, n).bias
        if b is not None:
            nb += 1; good = b.device.type == "cuda" and bool(torch.isfinite(b).all()) and float(b.abs().max()) > 0; ok4 &= good
print(f"[4a] attention biases loaded: {nb} {'PASS' if ok4 else 'FAIL'}"); ok &= ok4
TXT = ("The Roman Empire was the post-Republican state of ancient Rome. It is generally understood to mean the period and territory "
       "ruled by the Romans following Octavian's assumption of sole rule under the Principate in 27 BC. It included territories in "
       "Europe, North Africa, and Western Asia, and was ruled by emperors. The fall of the Western Roman Empire in AD 476 conventionally "
       "marks the end of classical antiquity and the beginning of the Middle Ages. Rome had expanded its rule to most of the "
       "Mediterranean and beyond. However, it was severely destabilised by civil wars and political conflicts, which culminated in "
       "the victory of Octavian over Mark Antony and Cleopatra at the Battle of Actium in 31 BC.")
x = tok(TXT, return_tensors="pt").input_ids.to("cuda:0")
with torch.no_grad():
    R.reset(); lg = m(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, :-1].float()
nll = float(torch.nn.functional.cross_entropy(lg, x[0, 1:].to(lg.device))); ppl = float(torch.tensor(nll).exp())
print(f"[4b] perplexity on a {x.shape[1]}-token encyclopedic passage: {ppl:.2f} {'PASS' if ppl < 15 else 'FAIL'} (bar < 15)"); ok &= ppl < 15
print("AWQ CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

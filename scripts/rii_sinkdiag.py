"""Diagnostic (dev seed 0): where does the RII trace mass go? Prints the top positions of Ifin (sum over all prompt
queries of the top-k heads' mean attention) and the share held by the first 4 positions."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R
from std import pidata

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--k", type=int, default=16); a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to("cuda").eval()
nH = m.config.num_attention_heads; sc = torch.load(a.heads); flat = sc.flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
s = pidata.stream(46, 24, 0)
ids = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, return_tensors="pt")
ids = (ids if torch.is_tensor(ids) else ids["input_ids"]).cuda(); T = ids.shape[1]
I, If = R.prefill_trace(m, ids, src); If = If[0].float()
top = If.argsort(descending=True)[:10]
print(f"T={T} total trace mass={If.sum():.1f} (= number of queries) share first4={If[:4].sum()/If.sum():.3f}")
print("top positions:", [(int(p), tok.convert_ids_to_tokens(int(ids[0, p])), round(float(If[p]), 1)) for p in top])
print("max inhibition beta*I at sink (beta=20):", float(20 * If[:4].max()), " median non-sink I:", float(If[4:].median()))

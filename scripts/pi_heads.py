"""Induction-head scores (repeated random tokens) for a model; saved as a [layers, heads] tensor."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM
from std import rif as R
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda"); a = ap.parse_args()
if os.environ.get("RIF_AWQ"):   # AutoAWQ 4-bit checkpoint (std/awq_load.py), layers split over the visible GPUs
    from std.awq_load import load_awq_llama; m = load_awq_llama(a.model, attn="rif")
else:
    m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")   # multi-GPU (opt-in)
         else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
sc = R.induction_scores(m, m.config.get_text_config().num_hidden_layers, device=a.device).cpu()
os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save(sc, a.out)
H = sc.shape[1]; order = sc.flatten().argsort(descending=True)
print("top-24 (layer, head, score):", [(int(i) // H, int(i) % H, round(float(sc.flatten()[i]), 3)) for i in order[:24]])
print("median", float(sc.median()))

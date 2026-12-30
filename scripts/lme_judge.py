"""Judge LongMemEval hypotheses with the official knowledge-update template (src/evaluation/evaluate_qa.py), using a local
judge model (official: GPT-4o). Greedy, 'yes' in the lowercased reply = correct. Writes a 'label' into every row."""
import argparse, json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument("--judge", required=True); ap.add_argument("files", nargs="+"); a = ap.parse_args()
KU = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the "
      "correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the "
      "response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect "
      "Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.")
tok = AutoTokenizer.from_pretrained(a.judge)
m = AutoModelForCausalLM.from_pretrained(a.judge, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
for f in a.files:
    d = json.load(open(f))
    for r in d["rows"]:
        if "label" in r: continue
        ids = tok.apply_chat_template([{"role": "user", "content": KU.format(r["question"], r["answer"], r["hyp"])}],
                                      add_generation_prompt=True, return_tensors="pt")
        ids = (ids if torch.is_tensor(ids) else ids["input_ids"]).to("cuda")
        with torch.no_grad(): out = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=10, do_sample=False)
        r["judge"] = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True); r["label"] = "yes" in r["judge"].lower()
    json.dump(d, open(f, "w"))
    arms = sorted({r["arm"] for r in d["rows"]})
    for arm in arms:
        rr = [r for r in d["rows"] if r["arm"] == arm]; print(f, arm, f"acc={sum(r['label'] for r in rr)/len(rr):.3f} n={len(rr)}")

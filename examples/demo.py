"""RII in one file: a key-value stream in which every key is updated many times, answered without and with RII.

    python examples/demo.py                                   # Qwen2.5-1.5B-Instruct on a GPU if there is one, else on the CPU
    python examples/demo.py --model Qwen/Qwen2.5-7B-Instruct  # the main model of the paper (about 16 GB of GPU memory)

The stream is made up here, so no data has to be downloaded. The paper uses 46 keys and 24 updates per key.
"""
import argparse, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R
from std import variants as V

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--updates", type=int, default=8)
ap.add_argument("--streams", type=int, default=3); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); a = ap.parse_args()

# 1. The context: six keys, each updated several times in random order. Only the last value of a key is current.
WORDS = {"fruit": "apple pear mango plum fig cherry lemon papaya melon grape", "city": "Lisbon Oslo Cairo Quito Hanoi Dublin Lima Riga Accra Perth",
         "metal": "iron copper zinc nickel silver cobalt lead tin gold chromium", "bird": "heron robin falcon owl stork magpie swan crane finch gull",
         "tool": "hammer chisel wrench saw drill file pliers clamp level plane", "color": "teal amber violet crimson beige indigo olive coral ivory maroon"}


def make_stream(seed):
    rng = random.Random(seed); vals = {k: rng.sample(w.split(), min(a.updates, 10)) for k, w in WORDS.items()}
    order = [k for k in vals for _ in vals[k]]; rng.shuffle(order); seen = dict.fromkeys(vals, 0); text = ""
    for k in order: text += f"{k}: {vals[k][seen[k]]}; "; seen[k] += 1
    return text, vals


# 2. The model, loaded with the attention function of this repository, and its 16 retrieval heads (random tokens, no task data).
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.device == "cpu" else torch.bfloat16, attn_implementation="rif").to(a.device).eval()
cfg = model.config.get_text_config(); score = R.induction_scores(model, cfg.num_hidden_layers, device=a.device); heads = {}
for i in score.flatten().argsort(descending=True)[:16].tolist(): heads.setdefault(i // cfg.num_attention_heads, []).append(i % cfg.num_attention_heads)

# 3. RII with the settings of the paper: gate theta = 3 nats and D = 4 tokens, trace fixed after the context, strength beta = 80.
GATE = "ci30d4+frz" + ("" if "llama" in a.model.lower() else "+csk4")      # csk4 = the rule for the first four positions; off for Llama models
BETA = 80.0


def encode(text): return tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(a.device)


hit, n = [0, 0], 0
for s in range(a.streams):
    stream, vals = make_stream(s); print(f"\nstream {s}\n{'key':8s}{'current value':16s}{'model alone':16s}with RII", flush=True)
    # The context is read once per method (GPrefix); every question is then answered from the stored state.
    Q = "What is the current value of {}? Reply with the value only."; MARK = "\n\nQuestion: "
    text = tok.apply_chat_template([{"role": "user", "content": "Read this stream of updates. A later value replaces an earlier one.\n\n" + stream + MARK + Q}],
                                   add_generation_prompt=True, tokenize=False, **V.tmpl_kwargs(tok, 0)) + "The current value is"
    context, rest = text.split(MARK); ids = encode(context); T = ids.shape[1]
    # nin = T: only the context adds to the trace, the question and the answer do not. beta = 0 is the model alone.
    methods = [R.GPrefix(model, ids, dict(src=heads, dst=heads, beta=b, gate=GATE, nin=T)) for b in (0.0, BETA)]
    for k in vals:
        r = [tok.decode(m.answer(encode(MARK + rest.format(k)), 8, stop_ids(tok)), skip_special_tokens=True).strip().split("\n")[0] for m in methods]
        hit = [h + (vals[k][-1].lower() in y.lower()) for h, y in zip(hit, r)]; n += 1; print(f"{k:8s}{vals[k][-1]:16s}{r[0]:16s}{r[1]}", flush=True)
print(f"\ncorrect: model alone {hit[0]} of {n}, with RII {hit[1]} of {n}")

"""BABILong (Kuratov et al., NeurIPS 2024 D&B; HF RMT-team/babilong-1k-samples), answered with the official prompts and scored
with the official compare_answers (both copied verbatim from github.com/booydar/babilong, babilong/prompts.py and metrics.py).
Chat input = the official get_formatted_input string as the user turn of the model's chat template (non-thinking for Qwen3).
Study phase (RII trace, ':q') = everything up to and including '</context>'; the question and generation prompt are the suffix.
qa1 rows carry conflict = the queried person was in a different location before the latest one (else static), and old = the
answer names one of those earlier locations. Data are read from parquet files (run this script with python -I)."""
import argparse, json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, variants as VAR

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--data", default="/path/to/data/babilong_dl/1k"); ap.add_argument("--task", default="qa1")
ap.add_argument("--lengths", nargs="+", default=["4k"]); ap.add_argument("--items", type=int, nargs=2, required=True, help="[lo, hi)")
ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--chunk", type=int, default=1024); ap.add_argument("--device", default="cuda")
a = ap.parse_args()

# ---- verbatim from babilong/prompts.py (qa1-qa3) ----
DEFAULT_PROMPTS = {
    'qa1': {
        'instruction':
            'I will give you context with the facts about positions of different persons hidden in some random text '
            'and a question. You need to answer the question based only on the information from the facts. '
            'If a person was in different locations, use the latest location to answer the question.',
        'examples':
            '<example>\n'
            'Charlie went to the hallway. Judith come back to the kitchen. Charlie travelled to balcony. '
            'Where is Charlie?\n'
            'Answer: The most recent location of Charlie is balcony.\n'
            '</example>\n\n'
            '<example>\n'
            'Alan moved to the garage. Charlie went to the beach. Alan went to the shop. Rouse '
            'travelled to balcony. Where is Alan?\n'
            'Answer: The most recent location of Alan is shop.\n'
            '</example>',
        'post_prompt':
            'Always return your answer in the following format: '
            'The most recent location of ’person’ is ’location’. Do not write anything else after that.'
    },
    'qa2': {
        'instruction':
            'I give you context with the facts about locations and actions of different persons '
            'hidden in some random text and a question.'
            'You need to answer the question based only on the information from the facts.\n'
            'If a person got an item in the first location and travelled to the second location '
            'the item is also in the second location. '
            'If a person dropped an item in the first location and moved to the second location '
            'the item remains in the first location.',
        'examples':
            '<example>\n'
            'Charlie went to the kitchen. Charlie got a bottle. Charlie moved to the balcony. '
            'Where is the bottle?\n'
            'Answer: The bottle is in the balcony.\n'
            '</example>\n'
            '<example>\n'
            'Alan moved to the garage. Alan got a screw driver. Alan moved to the kitchen. Where '
            'is the screw driver?\n'
            'Answer: The screw driver is in the kitchen.\n'
            '</example>',
        'post_prompt':
            'Always return your answer in the following format: The ’item’ is in ’location’. '
            'Do not write anything else after that.'
    },
    'qa3': {
        'instruction':
            'I give you context with the facts about locations and actions of different persons '
            'hidden in some random text and a question. '
            'You need to answer the question based only on the information from the facts.\n'
            'If a person got an item in the first location and travelled to the second location '
            'the item is also in the second location. '
            'If a person dropped an item in the first location and moved to the second location '
            'the item remains in the first location.',
        'examples':
            '<example>\n'
            'John journeyed to the bedroom. Mary grabbed the apple. Mary went back to the bathroom. '
            'Daniel journeyed to the bedroom. Daniel moved to the garden. Mary travelled to the kitchen. '
            'Where was the apple before the kitchen?\n'
            'Answer: Before the kitchen the apple was in the bathroom.\n'
            '</example>\n'
            '<example>\n'
            'John went back to the bedroom. John went back to the garden. John went back to the kitchen. '
            'Sandra took the football. Sandra travelled to the garden. Sandra journeyed to the bedroom. '
            'Where was the football before the bedroom?\n'
            'Answer: Before the bedroom the football was in the garden.\n'
            '</example>',
        'post_prompt':
            'Always return your answer in the following format: '
            'Before the $location_1$ the $item$ was in the $location_2$. Do not write anything else after that.'
    },
}
TASK_TEMPLATE = '{instruction}\n\n{examples}\n\n{post_prompt}'
USER_TEMPLATE = '<context>\n{context}\n</context>\n\nQuestion: {question}'
DEFAULT_TEMPLATE = f'{TASK_TEMPLATE}\n\n{USER_TEMPLATE}'


def get_formatted_input(context, question, examples, instruction, post_prompt, template=DEFAULT_TEMPLATE):
    formatted_input = template.format(instruction=instruction, examples=examples, post_prompt=post_prompt,
                                      context=context.strip(), question=question)
    return formatted_input.strip()


# ---- verbatim from babilong/metrics.py ----
TASK_LABELS = {'qa1': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office'],
               'qa2': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office'],
               'qa3': ['bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office']}


def preprocess_output(output):
    output = output.lower()
    output = output.split('.')[0]
    output = output.split('<context>')[0]
    output = output.split('<example>')[0]
    output = output.split('Question')[0]
    return output


def compare_answers(target, output, question, task_labels):
    output = preprocess_output(output)
    target = target.lower()
    task_labels = {label.lower() for label in task_labels}
    labels_in_question = {label for label in task_labels if label in question.lower()}
    labels_in_output = {label for label in task_labels if label in output}
    labels_in_output = labels_in_output - labels_in_question
    if ',' in target and len(target) > 3:
        subtargets = target.split(',')
        num_subtargets = len(subtargets)
        if all([t in labels_in_output for t in subtargets]) and len(labels_in_output) == num_subtargets:
            return True
    else:
        if target in labels_in_output and len(labels_in_output) == 1:
            return True
    return False
# ---- end verbatim ----


MOVE = re.compile(r"\b([A-Z][a-z]+) (?:went|journeyed|travelled|moved)(?: back)? to the (\w+)\.")
tok = AutoTokenizer.from_pretrained(a.model)
if os.environ.get("RIF_AWQ"):   # AutoAWQ 4-bit checkpoint (std/awq_load.py), layers split over the visible GPUs
    from std.awq_load import load_awq_llama; m = load_awq_llama(a.model, attn="rif")
else:
    m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")
         else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
dev = m.get_input_embeddings().weight.device
nL, nH = m.config.get_text_config().num_hidden_layers, m.config.get_text_config().num_attention_heads
sc = torch.load(a.heads); flat = sc.flatten().argsort(descending=True)
top = [(int(i) // nH, int(i) % nH) for i in flat[:a.k]]
low = [(int(i) // nH, int(i) % nH) for i in flat[len(flat) // 2:]]
rnd = random.Random(0).sample(low, a.k)


def as_dict(p):
    d = {}
    for l, h in p: d.setdefault(l, []).append(h)
    return d


SRC = dict(rii=as_dict(top), rand=as_dict(rnd))
STOP = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|eot_id|>"),
        tok.convert_tokens_to_ids("<end_of_turn>")} - {None, tok.unk_token_id}


def make(arm, ids):
    p = arm.split(":"); k = p[0]
    if k == "base": return R.Prefix(m, ids, {})
    if k in ("g", "gr"):
        S_ = SRC["rii"] if k == "g" else SRC["rand"]
        return R.GPrefix(m, ids, dict(src=S_, beta=float(p[2]), dst=S_ if (len(p) > 3 and p[3] == "src") else None, gate=p[1],
                                      nin=ids.shape[1] if p[-1] == "q" else None))
    raise ValueError(arm)


P0 = DEFAULT_PROMPTS[a.task]
res = dict(args=vars(a), top=top, rand=rnd, rows=[])
if os.path.exists(a.out): res = json.load(open(a.out))
done = {(r["len"], r["item"], r["arm"]) for r in res["rows"]}
R.REG["chunk"] = a.chunk
T0 = time.time()
for L in a.lengths:
    df = pd.read_parquet(os.path.join(a.data, L, f"{a.task}-00000-of-00001.parquet"))
    for it in range(*a.items):
        row = df.iloc[it]; q = row["question"]; tgt = row["target"]
        user = get_formatted_input(row["input"], q, P0["examples"], P0["instruction"], P0["post_prompt"])
        full = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))
        cut = full.index("</context>") + len("</context>")
        pre = tok(full[:cut], add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        suf = tok(full[cut:], add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        info = {}
        if a.task == "qa1":
            who = re.search(r"Where is (\w+)", q).group(1)
            locs = [loc for n, loc in MOVE.findall(row["input"]) if n == who]
            stale = sorted(set(locs[:-1]) - {tgt}) if locs else []
            info = dict(who=who, n_moves=len(locs), conflict=bool(stale), stale=stale, last_ok=bool(locs) and locs[-1] == tgt)
        for arm in a.arms.split(","):
            if (L, it, arm) in done: continue
            t0 = time.time(); P = make(arm, pre); R.REG["chunk"] = a.chunk
            raw = tok.decode(P.answer(suf, a.max_new, STOP), skip_special_tokens=True); del P; torch.cuda.empty_cache()
            ok = compare_answers(tgt, raw, q, TASK_LABELS[a.task])
            old = any(s in preprocess_output(raw) for s in info.get("stale", []))
            res["rows"].append(dict(len=L, item=it, arm=arm, T=int(pre.shape[1] + suf.shape[1]), target=tgt, raw=raw, ok=ok, old=old,
                                    sec=time.time() - t0, **info))
            print(f"{L} item={it} T={pre.shape[1]} {arm:28s} ok={ok} old={old} conflict={info.get('conflict')} {raw[:70]!r} ({time.time()-t0:.0f}s)", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"))
print(f"done {time.time()-T0:.0f}s")

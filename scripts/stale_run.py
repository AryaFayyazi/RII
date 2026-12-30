"""RII on STALE-12k paired (scripts/stale_build.py): natural dialogue histories where a later session implicitly invalidates
an earlier user state; dimension-1 yes/no probe, paired with a control without the update. Reader prompt = the LongMemEval reader
prompt used in scripts/lme_run.py (json history, sessions in date order). Score: first yes/no in the reply vs gold.
arms: as scripts/upd_run.py. Each item is decoded with std/rif.py Prefix(prompt[:-1]).answer(prompt[-1:])."""
import argparse, json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--types", default="knowledge-update"); ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max-new", type=int, default=24); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--chunk", type=int, default=1024); ap.add_argument("--part", default=""); ap.add_argument("--device", default="cuda")
a = ap.parse_args()
TPL = ("I will give you several history chats between you and a user. Please answer the question based on the relevant chat "
       "history.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer:")

tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device).eval()
nL, nH = m.config.get_text_config().num_hidden_layers, m.config.get_text_config().num_attention_heads
sc = torch.load(a.heads); flat = sc.flatten().argsort(descending=True)
top = [(int(i) // nH, int(i) % nH) for i in flat[:a.k]]
low = [(int(i) // nH, int(i) % nH) for i in flat[len(flat) // 2:]]
rnd = random.Random(0).sample(low, a.k)


def as_dict(p):
    d = {}
    for l, h in p: d.setdefault(l, []).append(h)
    return d


SRC = dict(rii=as_dict(top), rand=as_dict(rnd), allh={l: list(range(nH)) for l in range(nL)})
STOP = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|eot_id|>")}


def arm_cfg(arm):
    p = arm.split(":"); k = p[0]
    if k == "base": return {}
    if k == "abl": return dict(abl=SRC["rii"])
    if k == "rec": return dict(mode="recency", slope=float(p[1]))
    if k == "win": return dict(mode="window", W=int(p[1]), sinks=4)
    src = SRC[k]; return dict(src=src, beta=float(p[1]), dst=src if (len(p) > 2 and p[2] == "src") else None)


data = json.load(open("/path/to/data/stale/stale12k_pairs.json"))
assert all(data[2 * i]["uid"] == data[2 * i + 1]["uid"] for i in range(len(data) // 2))    # (upd, ctl) pairs are adjacent
if a.part:                                                # --part k/K: k-th contiguous slice of whole pairs
    k, K = (int(v) for v in a.part.split("/")); n = len(data) // 2; data = data[2 * (k * n // K):2 * ((k + 1) * n // K)]
if a.limit: data = data[:a.limit]


def prompt(x):
    ch = list(zip(x["dates"], x["sessions"])); h = ""
    for i, (d, s) in enumerate(ch):
        h += "\n### Session {}:\nSession Date: {}\nSession Content:\n{}\n".format(i + 1, d, "\n" + json.dumps(s))
    msg = TPL.format(h, x["question_date"], x["question"])
    ids = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, return_tensors="pt")
    ids = (ids if torch.is_tensor(ids) else ids["input_ids"]).to(a.device)
    txt = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=False)
    return ids, R.query_start(tok, txt, "\n\nCurrent Date:", ids.cpu())     # nin: first token of the query (after the chats)


res = dict(args=vars(a), top=top, rand=rnd, rows=[])
if os.path.exists(a.out): res = json.load(open(a.out))
done = {(r["qid"], r["arm"]) for r in res["rows"]}
T0 = time.time()
for n, x in enumerate(data):
    ids = None
    for arm in a.arms.split(","):
        if (x["qid"], arm) in done: continue
        if ids is None: ids, nin = prompt(x)
        R.REG["chunk"] = a.chunk
        if arm.startswith("g:"):    # gated RII g:GATE:B[:src][:q] (std/rif.py GPrefix); :q = study phase only (the chat history)
            gp = arm.split(":")
            P = R.GPrefix(m, ids[:, :-1], dict(src=SRC["rii"], beta=float(gp[2]), dst=SRC["rii"] if (len(gp) > 3 and gp[3] == "src") else None,
                                               gate=gp[1], nin=nin if gp[-1] == "q" else None))
        else: P = R.Prefix(m, ids[:, :-1], arm_cfg(arm))
        R.REG["chunk"] = a.chunk
        hyp = tok.decode(P.answer(ids[:, -1:], a.max_new, STOP), skip_special_tokens=True); del P
        yn = re.search(r"\b(yes|no)\b", hyp.lower()); pred = yn.group(1) if yn else ""
        res["rows"].append(dict(qid=x["qid"], uid=x["uid"], cond=x["cond"], type=x["type"], arm=arm, T=int(ids.shape[1]), gold=x["gold"],
                                hyp=hyp, pred=pred, label=int(pred == x["gold"])))
    torch.cuda.empty_cache()
    if ids is not None:
        os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"))
        print(f"{n+1}/{len(data)} T={ids.shape[1]} {time.time()-T0:.0f}s", flush=True)
print("done")

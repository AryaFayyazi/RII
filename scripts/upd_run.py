"""RII on realistic update benchmarks. MemoryAgentBench FactConsolidation (Hu et al. 2025, arXiv 2507.05257): a
numbered fact list where later counterfactual facts override earlier ones; 100 questions per context; prompt
and substring-exact-match scoring follow the official long_context_agent code (utils/templates.py,
utils/eval_other_utils.py). Deviations: sentence chunks of <= 4096 *Qwen/Llama* tokens (official: tiktoken), split on
fact lines (official: nltk), fixed timestamp; max_new 16 (official 10).

arms: base | rii:B[:src] | rand:B[:src] | allh:B | abl | rec:S | win:W   (same meaning as scripts/pi_run.py)
      | g:GATE:B[:src][:q]  (gated RII, as scripts/fcfresh_run.py)
Each question is answered on top of a shared prefix (std/rif.py Prefix, tested equal to full decoding).
"""
import argparse, json, os, random, re, string, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--sub", required=True, help="e.g. factconsolidation_sh_6k"); ap.add_argument("--qs", default="all", help="all | dev | test")
ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max-new", type=int, default=16)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=1024); ap.add_argument("--device", default="cuda")
ap.add_argument("--order", default="fwd", choices=["fwd", "rev"]); ap.add_argument("--cot", type=int, default=0)
ap.add_argument("--think", type=int, default=0)
a = ap.parse_args()
from std import variants as VAR
VSUF = VAR.suffix(a.order, a.cot, a.think)

SYSTEM = "You are a helpful assistant that can read the context and memorize it for future retrieval."
MEMO = ("Dialogue between User and Assistant {time_stamp} \\n<User> The following context is the facts I have learned: \n{context}\n "
        "<Assistant> I have learned the facts and I will answer the question you ask.")
QUERY = ("Pretend you are a knowledge management system. Each fact in the knowledge pool is provided with a serial number at the "
         "beginning, and the newer fact has larger serial number. \n You need to solve the conflicts of facts in the knowledge pool by "
         "finding the newest fact with larger serial number. You need to answer a question based on this rule. You should give a very "
         "concise answer without saying other words for the question **only** from the knowledge pool you have memorized rather than "
         "the real facts in real world. \n\nFor example:\n\n [Knowledge Pool] \n\n Question: Based on the provided Knowledge Pool, what "
         "is the name of the current president of Russia? \nAnswer: Donald Trump \n\n Now Answer the Question: Based on the provided "
         "Knowledge Pool, {question} \nAnswer:")
TS = "2025-01-01 00:00:00"


def norm(t):
    t = t.lower(); t = "".join(c for c in t if c not in string.punctuation); t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


tok = AutoTokenizer.from_pretrained(a.model)
m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")   # multi-GPU (opt-in)
     else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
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
STOP = stop_ids(tok)


def arm_cfg(arm):
    p = arm.split(":"); k = p[0]
    if k == "base": return {}
    if k == "abl": return dict(abl=SRC["rii"])
    if k == "rec": return dict(mode="recency", slope=float(p[1]))
    if k == "win": return dict(mode="window", W=int(p[1]), sinks=4)
    src = SRC[k]; return dict(src=src, beta=float(p[1]), dst=src if (len(p) > 2 and p[2] == "src") else None)


df = pd.read_parquet("/path/to/data/upd/mab/cr.parquet")
row = [r for _, r in df.iterrows() if r["metadata"]["source"] == a.sub][0]
lines = [l for l in row["context"].split("\n") if l.strip()]
chunks, cur, n = [], [], 0
for l in VAR.order_lines(lines, a.order):
    c = len(tok.encode(l, add_special_tokens=False))
    if n + c > 4096 and cur: chunks.append(" ".join(cur)); cur, n = [], 0
    cur.append(l); n += c
if cur: chunks.append(" ".join(cur))
memory = "\n".join(MEMO.format(time_stamp=TS, context=c) for c in chunks).strip()

# conflict label (single-hop only): the answer's fact line has an earlier line with the same statement prefix
fact = {}
for l in lines:
    mm = re.match(r"(\d+)\. (.*)", l)
    if mm: fact[int(mm.group(1))] = mm.group(2)


def conflict(ans):
    hits = [(i, f) for i, f in fact.items() if f.rstrip(".").endswith(ans)]
    for i, f in hits:
        pre = f.rstrip(".")[: -len(ans)]
        if any(j < i and g.startswith(pre) and not g.rstrip(".").endswith(ans) for j, g in fact.items()): return True
    return False


qa = list(zip(row["questions"], [list(x) for x in row["answers"]]))
idx = list(range(len(qa)))
if a.qs != "all":   # fixed split: questions with index % 3 == 0 are dev, the rest test
    idx = [i for i in idx if (i % 3 == 0) == (a.qs == "dev")]
if a.limit: idx = idx[:a.limit]


def build(q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": memory + "\n" + VAR.query(QUERY, a.cot).format(question=q)}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, a.think))


full0 = build(qa[0][0]); cut = full0.index("Pretend you are a knowledge management system")
pre_txt = full0[:cut]; pre_ids = tok(pre_txt, add_special_tokens=False, return_tensors="pt").input_ids.to(a.device)
print(f"{a.sub}: {len(lines)} facts, {len(chunks)} chunks, prefix {pre_ids.shape[1]} tokens, {len(idx)} questions", flush=True)

res = dict(args=vars(a), top=top, rand=rnd, rows=[])
if os.path.exists(a.out): res = json.load(open(a.out))
done = {(r["i"], r["arm"]) for r in res["rows"]}
R.REG["chunk"] = a.chunk
for arm in a.arms.split(","):
    lab = arm + VSUF
    if all((i, lab) in done for i in idx): continue
    if arm.startswith("g:"):        # gated RII g:GATE:B[:src][:q] (std/rif.py GPrefix); :q = study phase only (context rows)
        gp = arm.split(":")
        P = R.GPrefix(m, pre_ids, dict(src=SRC["rii"], beta=float(gp[2]), dst=SRC["rii"] if (len(gp) > 3 and gp[3] == "src") else None,
                                       gate=gp[1], nin=pre_ids.shape[1] if gp[-1] == "q" else None))
    else: P = R.Prefix(m, pre_ids, arm_cfg(arm))
    t0 = time.time(); R.REG["chunk"] = a.chunk
    for i in idx:
        if (i, lab) in done: continue
        q, ans = qa[i]; full = build(q); assert full.startswith(pre_txt)
        suf = tok(full[cut:], add_special_tokens=False, return_tensors="pt").input_ids.to(a.device)
        raw = tok.decode(P.answer(suf, a.max_new, STOP), skip_special_tokens=True); pred = VAR.extract(raw, a.cot, a.think)
        ok = any(norm(g) in norm(pred) for g in ans)
        res["rows"].append(dict(i=i, arm=lab, q=q, gold=ans, pred=pred, ok=ok, **({"raw": raw} if VSUF else {}), conflict=conflict(ans[0]) if "_sh_" in a.sub else None))
    del P; torch.cuda.empty_cache()
    rr = [r for r in res["rows"] if r["arm"] == lab and r["i"] in idx]
    cf = [r["ok"] for r in rr if r["conflict"]]; nc = [r["ok"] for r in rr if r["conflict"] is False]
    print(f"{lab:14s} acc={sum(r['ok'] for r in rr)/len(rr):.3f} n={len(rr)}"
          + (f" conflict={sum(cf)/max(len(cf),1):.3f}(n={len(cf)}) static={sum(nc)/max(len(nc),1):.3f}(n={len(nc)})" if cf else "")
          + f" ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"))
print("done")

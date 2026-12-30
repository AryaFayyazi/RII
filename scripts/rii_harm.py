"""Harm checks for RII on ordinary tasks (the inhibition is active on every prompt).
gsm8k: greedy CoT, last number vs gold.  mmlu: 0-shot letter choice by next-token logits.
hotpot: distractor setting (10 paragraphs), greedy short answer, EM and F1."""
import argparse, json, os, random, re, string, sys, time, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import torch
from transformers import DynamicCache
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R
from std import variants as VAR   # tmpl_kwargs: enable_thinking=False only for templates that know it (Qwen3)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--task", required=True, choices=["gsm8k", "mmlu", "hotpot"]); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
ap.add_argument("--split", default="test", help="test (preregistered C4 samples) | dev (GSM8K train, MMLU validation, HotpotQA train)")
ap.add_argument("--nosink", type=int, default=0)
ap.add_argument("--seed", type=int, default=0, help="sample seed (0 = the C4 samples); seed != 0 excludes every item C4 used")
ap.add_argument("--mmlu-mode", default="logits", help="logits (C4: argmax over A-D logits) | gen (greedy 2 tokens, first A-D letter; works for gated arms)")
ap.add_argument("--exclude-ids", nargs="*", default=[], help="result JSON files whose row ids are excluded from the draw")
ap.add_argument("--exclude", nargs="*", default=[], help="SEED:N ... also exclude the items an earlier run with --seed SEED --n N "
                "drew (same split/task), e.g. --seed 2 --exclude 1:200 for a sample disjoint from confirmation F")
ap.add_argument("--ids-from", nargs="*", default=[], help="result JSON files: answer exactly their items, in their order (--seed, --n and the exclusions are not used)")
ap.add_argument("--part", default="", help="k/K: run only the k-th of K slices of the sample (merge the outputs afterwards)")
a = ap.parse_args()
R.REG["nosink"] = a.nosink
tok = AutoTokenizer.from_pretrained(a.model)
if os.environ.get("RIF_AWQ"):   # AutoAWQ 4-bit checkpoint (std/awq_load.py), layers split over the visible GPUs
    from std.awq_load import load_awq_llama; m = load_awq_llama(a.model, attn="rif")
else:
    m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")   # multi-GPU (opt-in)
         else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
nL, nH = m.config.get_text_config().num_hidden_layers, m.config.get_text_config().num_attention_heads
sc = torch.load(a.heads); flat = sc.flatten().argsort(descending=True)
SRC = {}
for i in flat[:a.k]: SRC.setdefault(int(i) // nH, []).append(int(i) % nH)
STOP = stop_ids(tok)


def enc(text):
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt", **VAR.tmpl_kwargs(tok, 0))
    if not torch.is_tensor(ids): ids = ids["input_ids"]
    return ids.to(a.device)


def setup(arm, ids):
    p = arm.split(":")
    if p[0] == "base": R.reset(); return
    beta = float(p[1]); dst = SRC if (len(p) > 2 and p[2] == "src") else None
    I, Ifin = R.prefill_trace(m, ids, SRC)
    R.reset(mode="apply", beta=beta, dst=dst, I=I, Ifin=Ifin)


def set_attn(name):
    for c in {id(m.config): m.config, id(m.config.get_text_config()): m.config.get_text_config()}.values(): c._attn_implementation = name


@torch.no_grad()
def greedy(ids, arm, max_new):
    p = arm.split(":")
    if p[0] in ("fbase", "fg"):                           # fast path (std/rif_fast.py): stock SDPA base / sparse-event RII
        from std import rif_fast as RF
        set_attn("rif_fast")
        if p[0] == "fg": assert p[4] == "q", arm
        P = RF.FastRII(m, ids[:, :-1], None if p[0] == "fbase" else dict(src=SRC, beta=float(p[2]), dst=R.dst_spec(p[3], SRC, nH, flat), gate=p[1], nin=NIN, own=OWN))
        out = P.answer(ids[:, -1:], max_new, STOP); del P; R.reset(); RF.freset(); set_attn("rif")
        return tok.decode(out, skip_special_tokens=True)
    if p[0] == "g":                                       # gated RII (std/rif.py GPrefix), online over generated tokens
        P = R.GPrefix(m, ids[:, :-1], dict(src=SRC, beta=float(p[2]), dst=R.dst_spec(p[3], SRC, nH, flat) if len(p) > 3 and p[3] != "q" else None, gate=p[1],
                                           nin=NIN if p[-1] == "q" else None, own=OWN))   # g:GATE:B:src:q = study phase only
        out = P.answer(ids[:, -1:], max_new, STOP); del P; R.reset(); return tok.decode(out, skip_special_tokens=True)
    if p[0] == "rii" and "frz" not in p:
        dst = SRC if (len(p) > 2 and p[2] == "src") else None
        out = R.generate(m, ids, max_new, STOP, src=SRC, beta=float(p[1]), dst=dst, online=True)
        return tok.decode(out, skip_special_tokens=True)
    setup(arm, ids); cache = R.new_cache(m); out = []
    o = m(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cache, use_cache=True); L = ids.shape[1]
    nxt = o.logits[:, -1].argmax(-1, keepdim=True)
    for _ in range(max_new):
        t = int(nxt)
        if t in STOP: break
        out.append(t); L += 1
        o = m(input_ids=nxt, attention_mask=torch.ones(1, L, dtype=torch.long, device=ids.device), past_key_values=cache, use_cache=True)
        nxt = o.logits[:, -1].argmax(-1, keepdim=True)
    R.reset(); return tok.decode(out, skip_special_tokens=True)


@torch.no_grad()
def last_logits(ids, arm):
    setup(arm, ids); lg = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1].float(); R.reset(); return lg


def norm(s):
    s = s.lower(); s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())


def f1(p, g):
    p, g = norm(p).split(), norm(g).split(); c = sum((collections.Counter(p) & collections.Counter(g)).values())
    if c == 0: return 0.0
    pr, rc = c / len(p), c / len(g); return 2 * pr * rc / (pr + rc)


C4N = dict(gsm8k=200, mmlu=500, hotpot=200)


def pick(N, seed=None, n=None, exclude=None, top=True):
    """n indices from range(N) under seed; for seed != 0 the C4 indices (seed 0, C4 n) are excluded, and so are the
    indices drawn by every earlier SEED:N in exclude (unchanged draws when exclude is empty)."""
    if top and a.ids_from: ids = [int(r["id"]) for f in a.ids_from for r in json.load(open(f))["rows"]]; assert len(set(ids)) == len(ids) and max(ids) < N; return ids
    seed, n = (a.seed, a.n) if seed is None else (seed, n); exclude = a.exclude if exclude is None else exclude
    if seed == 0: return random.Random(0).sample(range(N), n)
    used = set(random.Random(0).sample(range(N), C4N[a.task])) if a.split == "test" else set()
    for e in exclude:                                     # "S:N" = the draw --seed S --n N; "S:N/S2:N2/..." = that draw made
        e0, *sub = e.split("/")                           # with --exclude S2:N2 ... (reproduces nested confirmation samples)
        es, en = (int(v) for v in e0.split(":")); used |= set(pick(N, es, en, sub, top=False))
    if top:                                               # --exclude-ids: every item id in earlier result files (same split/task)
        for f in a.exclude_ids: used |= {int(r["id"]) for r in json.load(open(f))["rows"]}
    rest = [i for i in range(N) if i not in used]; return random.Random(seed).sample(rest, n)


def part(idx):
    """--part k/K: the k-th of K contiguous slices of the drawn indices (the draw itself is unchanged)."""
    if not a.part: return idx
    k, K = (int(v) for v in a.part.split("/")); n = len(idx); return idx[k * n // K:(k + 1) * n // K]


def items():
    if a.task == "gsm8k":
        df = pd.read_parquet("/models/datasets--openai--gsm8k/snapshots/e53f048856ff4f594e959d75785d2c2d37b678ee/main/test-00000-of-00001.parquet"
                             if a.split == "test" else "/models/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet")
        idx = part(pick(len(df)))
        for i in idx:
            r = df.iloc[i]; yield dict(id=int(i), prompt=r["question"] + "\nSolve step by step. End with 'The answer is <number>.'",
                                        gold=r["answer"].split("####")[-1].strip().replace(",", ""))
    elif a.task == "mmlu":
        df = pd.read_parquet("/models/datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all/" + ("test" if a.split == "test" else "validation") + "-00000-of-00001.parquet")
        idx = part(pick(len(df)))
        for i in idx:
            r = df.iloc[i]; ch = list(r["choices"])
            q = r["question"] + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", ch)) + "\nAnswer with the letter only."
            yield dict(id=int(i), prompt=q, gold="ABCD"[int(r["answer"])])
    else:
        df = pd.read_parquet("/models/datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor/" + ("validation-00000-of-00001" if a.split == "test" else "train-00000-of-00002") + ".parquet")
        idx = part(pick(len(df)))
        for i in idx:
            r = df.iloc[i]; ctx = r["context"]
            paras = "\n\n".join(f"{t}: {''.join(s)}" for t, s in zip(ctx["title"], ctx["sentences"]))
            yield dict(id=int(i), prompt=f"{paras}\n\nQuestion: {r['question']}\nAnswer with a short phrase only.", gold=r["answer"])


arms = a.arms.split(","); rows = []; T0 = time.time()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); PART = a.out + ".part"                                                      # rows so far; a run stopped by a time limit continues here
KEY = {k: v for k, v in vars(a).items() if k not in ("out", "device")}
if os.path.exists(PART):
    d = json.load(open(PART)); assert d["args"] == json.loads(json.dumps(KEY)), "the partial file belongs to other settings"; rows = d["rows"]; print("continuing after", len(rows), "items", flush=True)
DONE = {r["id"] for r in rows}
letters = [tok.encode(l, add_special_tokens=False)[0] for l in "ABCD"]
for it in items():
    if it["id"] in DONE: continue
    ids = enc(it["prompt"]); row = dict(id=it["id"], gold=it["gold"], T=int(ids.shape[1]))
    # study-phase-only arms (":q"): the query starts at "\n\nQuestion:" (HotpotQA); GSM8K / MMLU prompts are all query
    NIN = R.query_start(tok, tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0)),
                        "\n\nQuestion:" if a.task == "hotpot" else it["prompt"][:40], ids.cpu())
    row["nin"] = NIN
    OWN = R.own_spec(tok, tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0)), it["prompt"], ids.cpu(), NIN, **VAR.tmpl_kwargs(tok, 0)) if "+at" in a.arms else None
    for arm in arms:
        if a.task == "mmlu" and a.mmlu_mode == "gen":
            ans = greedy(ids, arm, 2).strip(); mm = re.search(r"[ABCD]", ans[:3]); pred = mm.group(0) if mm else ""
            row[arm] = dict(pred=pred, ok=pred == it["gold"], ans=ans)
        elif a.task == "mmlu":
            lg = last_logits(ids, arm); pred = "ABCD"[int(lg[letters].argmax())]; row[arm] = dict(pred=pred, ok=pred == it["gold"])
        elif a.task == "gsm8k":
            ans = greedy(ids, arm, 512); nums = re.findall(r"-?\d[\d,]*\.?\d*", ans)
            pred = nums[-1].replace(",", "").rstrip(".") if nums else ""
            ok = False
            try: ok = abs(float(pred) - float(it["gold"])) < 1e-6
            except ValueError: pass
            row[arm] = dict(pred=pred, ok=ok, ans=ans[-300:])
        else:
            ans = greedy(ids, arm, 32).strip().split("\n")[0]
            row[arm] = dict(pred=ans, ok=norm(ans) == norm(it["gold"]), f1=f1(ans, it["gold"]))
    rows.append(row)
    if len(rows) % 20 == 0:
        json.dump(dict(args=KEY, rows=rows), open(PART + ".tmp", "w")); os.replace(PART + ".tmp", PART)
        print(len(rows), {arm: round(sum(r[arm]["ok"] for r in rows) / len(rows), 3) for arm in arms}, f"{time.time()-T0:.0f}s", flush=True)
summ = {arm: dict(acc=sum(r[arm]["ok"] for r in rows) / len(rows)) for arm in arms}
if a.task == "hotpot":
    for arm in arms: summ[arm]["f1"] = sum(r[arm]["f1"] for r in rows) / len(rows)
print("RESULT", a.task, summ, flush=True)
json.dump(dict(args=vars(a), summary=summ, rows=rows), open(a.out, "w"))
if os.path.exists(PART): os.remove(PART)

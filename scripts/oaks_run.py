"""OAKS-Novel (adobe-research/OAKS @0bbc4b3, Adobe Research license, noncommercial research; Lee et al., ACL 2026) under
attention arms, stepwise: after each chunk c the same questions are asked and scored against chunk_to_answer[c].

Prompt = the official one (kaistAI/OAKS @c1a76e6: system_common_novel.txt, user_novel.txt; options "A.  text\\n"; context =
"\\n".join(chunks[:c+1])) in the model's chat template, followed by the assistant prefix '{"answer": "' that the official
instructions ask for. Score = next-token log-probability of each option letter (single tokens, checked); prediction = argmax
(no chain of thought: deterministic, identical decoding for every arm). Deviation from the official protocol: no truncation;
only time steps whose whole book-so-far fits --cap tokens are scored.

One pass per (book, arm): the prefix is the longest admissible book-so-far; time steps are served by FastRII.set_ctx
(cache crop; exact, tests/test_rif.py::test_fast_checkpoints_exact). Chunks are tokenised piecewise ("\\n" + chunk) so every
book-so-far is a token prefix of the next. RII study phase = the system prompt and book-so-far (nin = its length); the
question, options and answer prefix add no trace.
Item category at (question, c): cannot = gold is "We cannot answer this question at this point"; first = the answer state at c
is the first answerable state; updated = an earlier, different answerable state exists (a stale answer is in the context).
Split (fixed before any scoring): DEV books = sha256(bid) % 5 == 0 (P24, P12, P13, P11), TEST = the other 15."""
import argparse, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, rif_fast as RF, variants as VAR

EXT = os.environ.get("RII_OAKS", "/path/to/data")
DATA = f"{EXT}/oaks/data/oaks-novel/oaks-n.split_2k.json"; PROMPTS = f"{EXT}/oaks_code/data/prompt/oaks-n"
CANT = "We cannot answer this question at this point"; APFX = '{"answer": "'
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--arms", required=True, help="fbase,fg:GATE:BETA:src:q"); ap.add_argument("--split", required=True, choices=["dev", "test"])
ap.add_argument("--cap", type=int, required=True, help="max tokens of the whole prompt (book-so-far + longest question)")
ap.add_argument("--books", nargs="*", default=None); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif_fast").to(a.device).eval()
nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
SYS = open(f"{PROMPTS}/system_common_novel.txt").read(); USR = open(f"{PROMPTS}/user_novel.txt").read()
MARK = "⁣CTX⁣"
msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": USR.replace("{context}", MARK)}]
full = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0)) + APFX
HEAD, TAIL = full.split(MARK); assert "{question}" in TAIL and "{options}" in TAIL
LET = [tok(APFX + L, add_special_tokens=False).input_ids[-1] for L in "ABCDEFGHIJKLMNOP"]


def h(s): return int(hashlib.sha256(str(s).encode()).hexdigest(), 16)


def enc(s): return tok(s, add_special_tokens=False).input_ids


def category(v, c):
    seen = []
    for i in range(c + 1):
        x = v["chunk_to_answer"][str(i)]
        if x != CANT and (not seen or seen[-1] != x): seen.append(x)
    g = v["chunk_to_answer"][str(c)]
    return "cannot" if g == CANT else ("updated" if len(seen) > 1 else "first"), len(seen)


books = [b for b in json.load(open(DATA)) if (h(b["meta"]["bid"]) % 5 == 0) == (a.split == "dev")]
if a.books: books = [b for b in books if b["meta"]["bid"] in a.books]
out = []; t0 = time.time()
for b in books:
    bid = b["meta"]["bid"]; nch = b["meta"]["num_chunks"]; qas = list(b["data"]["qas"].items())
    head = enc(HEAD)                                                     # the rendered template already carries BOS if any
    tails = []
    for qt, v in qas:
        opts = "".join(f"{chr(65 + i)}.  {o}\n" for i, o in enumerate(v["options"])); assert len(v["options"]) <= len(LET)
        t = enc(TAIL.replace("{question}", qt).replace("{options}", opts))
        assert enc(TAIL.replace("{question}", qt).replace("{options}", opts) + "C")[:len(t)] == t
        tails.append((qt, v, t))
    tmax = max(len(t) for _, _, t in tails)
    ids, ends = list(head), []
    for c in range(nch):
        piece = enc(("\n" if c else "") + b["data"]["chunks"][str(c)])
        if len(ids) + len(piece) + tmax > a.cap: break
        ids += piece; ends.append(len(ids))
    if not ends: continue
    ids_t = torch.tensor([ids], device=a.device); res = {}
    for arm in a.arms.split(","):
        ts = time.time(); p = arm.split(":")
        if p[0] == "fbase": P = RF.FastRII(m, ids_t, None)
        else:
            assert p[0] == "fg" and p[3] == "src" and p[4] == "q", arm
            P = RF.FastRII(m, ids_t, dict(src=src, beta=float(p[2]), dst=src, gate=p[1], nin=len(ids)))
        tp = time.time() - ts
        for c in reversed(range(len(ends))):
            P.set_ctx(ends[c])
            for qi, (qt, v, t) in enumerate(tails):
                lg = P.answer(torch.tensor([t], device=a.device), 0, set(), logits_only=True)[0, -1].float()
                lp = torch.log_softmax(lg, -1)[LET[:len(v["options"])]].tolist()
                res.setdefault((c, qi), {})[arm] = dict(lp=lp, pred=max(range(len(lp)), key=lambda i: lp[i]))
        del P; R.reset(); RF.freset(); torch.cuda.empty_cache() if a.device.startswith("cuda") else None
        print(bid, arm, f"chunks {len(ends)}/{nch} T={len(ids)} prefix {tp:.0f}s total {time.time() - ts:.0f}s", flush=True)
    for (c, qi), r in sorted(res.items()):
        qt, v, _ = tails[qi]; cat, nst = category(v, c); gold = v["options"].index(v["chunk_to_answer"][str(c)])
        row = dict(bid=bid, qid=v["question_id"], chunk=c, T=ends[c], cat=cat, n_states=nst, gold=gold, n_opt=len(v["options"]))
        for arm, x in r.items(): row[arm] = dict(lp=[round(y, 4) for y in x["lp"]], pred=x["pred"], ok=x["pred"] == gold)
        out.append(row)
    json.dump(dict(args=vars(a), src={str(k): v for k, v in src.items()}, rows=out), open(a.out, "w"))
    print(bid, "done", f"{time.time() - t0:.0f}s", flush=True)
for arm in a.arms.split(","):
    for cat in ("updated", "first", "cannot"):
        rr = [r for r in out if r["cat"] == cat]
        if rr: print(arm, cat, f"acc={sum(r[arm]['ok'] for r in rr) / len(rr):.3f} n={len(rr)}")

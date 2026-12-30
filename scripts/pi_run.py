"""Run proactive-interference streams through a chat model under several attention arms; greedy answers, scored.

arms (comma-separated):  base | abl | win:W | pe:B[:dst] | gpred:B[:dst] | gpe:B[:dst] | g:GATE:B[:dst] | rii:B[:dst] | rand:B[:dst] | allh:B[:dst] | rec:S | h2o:HH:RR | dola:high|low
  rii  = trace driven by the top-k induction heads (the mechanism); rand = k random low-induction heads; allh = all heads
  dst  = all (every head, default) | src (only the driving heads)
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import DynamicCache
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R
from std import variants as VAR   # tmpl_kwargs: enable_thinking=False only for templates that know it (Qwen3)
from std import pidata

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True, help="induction score .pt [layers, heads]")
ap.add_argument("--k", type=int, default=16); ap.add_argument("--keys", type=int, default=46)
ap.add_argument("--updates", type=int, nargs="+", required=True); ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
ap.add_argument("--max-new", type=int, default=0); ap.add_argument("--attn", default="rif"); ap.add_argument("--chunk", type=int, default=1024)
ap.add_argument("--nosink", type=int, default=0, help="first N positions never accumulate RII trace (attention sinks)")
ap.add_argument("--onlysink", type=int, default=0, help="control: only the first N positions accumulate trace")
ap.add_argument("--instr", type=int, default=0, help="append the fixed recency instruction INSTR after the question (PREREG V baseline)")
ap.add_argument("--sample", type=float, nargs=3, default=None, help="temp top_p top_k: seeded sampling (default greedy)")
ap.add_argument("--nsamp", type=int, default=1, help="samples per stream with --sample (sample i uses generator seed 1000*seed+i for every arm)")
ap.add_argument("--prefill", default="", help="start of the reply, given to every arm alike (models that ignore the answer format; PREREG NW-A1)"); ap.add_argument("--think", type=int, default=0, help="Qwen3 thinking mode; scored on the text after the last </think> (none -> empty)")
a = ap.parse_args()
R.REG["nosink"] = a.nosink; R.REG["onlysink"] = a.onlysink
tok = AutoTokenizer.from_pretrained(a.model)
if os.environ.get("RIF_AWQ"):   # AutoAWQ 4-bit checkpoint (std/awq_load.py), layers split over the visible GPUs
    from std.awq_load import load_awq_llama; m = load_awq_llama(a.model, attn=a.attn)
else:
    m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=a.attn, device_map="auto") if os.environ.get("RIF_DEVMAP")   # multi-GPU (opt-in)
         else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=a.attn).to(a.device)).eval()
nL, nH = m.config.get_text_config().num_hidden_layers, m.config.get_text_config().num_attention_heads
sc = torch.load(a.heads)
flat = sc.flatten().argsort(descending=True)
top = [(int(i) // nH, int(i) % nH) for i in flat[:a.k]]
low = [(int(i) // nH, int(i) % nH) for i in flat[len(flat) // 2:]]
rnd = random.Random(0).sample(low, a.k)


def as_dict(pairs):
    d = {}
    for l, h in pairs: d.setdefault(l, []).append(h)
    return d


SRC = dict(rii=as_dict(top), rand=as_dict(rnd), allh={l: list(range(nH)) for l in range(nL)})


@torch.no_grad()
def greedy(ids, max_new):
    cache = R.new_cache(m); out = []
    o = m(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cache, use_cache=True, logits_to_keep=1)
    nxt = R.pick(o.logits[:, -1]); L = ids.shape[1]
    for _ in range(max_new):
        t = int(nxt); out.append(t)
        if t in stop_ids(tok): break
        L += 1
        o = m(input_ids=nxt, attention_mask=torch.ones(1, L, dtype=torch.long, device=ids.device), past_key_values=cache, use_cache=True)
        nxt = R.pick(o.logits[:, -1])
    return tok.decode(out, skip_special_tokens=True)


def set_attn(name):
    for c in {id(m.config): m.config, id(m.config.get_text_config()): m.config.get_text_config()}.values(): c._attn_implementation = name


def run_arm(arm, ids, max_new):
    p = arm.split(":"); kind = p[0]
    set_attn(a.attn)
    R.REG["chunk"] = a.chunk
    if kind in ("fbase", "fg"):    # fast path (std/rif_fast.py): stock SDPA base / sparse-event RII (method of record only)
        from std import rif_fast as RF
        stop = stop_ids(tok)
        assert kind == "fbase" or p[-1] == "q", arm
        set_attn("rif_fast")
        P = RF.FastRII(m, ids[:, :-1], None if kind == "fbase" else
                       dict(src=SRC["rii"], beta=float(p[2]), dst=R.dst_spec(p[3], SRC["rii"], nH, flat), gate=p[1], nin=NIN, own=OWN))
        out = P.answer(ids[:, -1:], max_new, stop); del P; set_attn(a.attn); torch.cuda.empty_cache()
        return tok.decode(out, skip_special_tokens=True)
    if kind == "base":
        R.reset(chunk=a.chunk); return greedy(ids, max_new)
    if kind == "abl":   # zero the output of the k top induction heads (no inhibition): is RII more than removing them?
        R.reset(abl=SRC["rii"], chunk=a.chunk); ans = greedy(ids, max_new); R.reset(); return ans
    if kind == "pe":    # prediction-error-gated RII (exploratory): top-k induction heads, online
        stop = stop_ids(tok)
        dst = None if len(p) < 3 or p[2] == "all" else SRC["rii"]
        out = R.generate_pe(m, ids, max_new, stop, SRC["rii"], float(p[1]), dst=dst); torch.cuda.empty_cache()
        return tok.decode(out, skip_special_tokens=True)
    if kind in ("g", "gr"):        # gated RII, g:GATE:B[:src] (GATE: pe | pred | cueM, joined by '+'); gr = same, driven by k random low-induction heads
        S_ = SRC["rii"] if kind == "g" else SRC["rand"]                                       # as in scripts/fcfresh_run.py
        stop = stop_ids(tok)
        dst = None if len(p) < 4 else S_ if p[3] in ("q", "other") else R.dst_spec(p[3], S_, m.config.get_text_config().num_attention_heads, flat)   # unknown names fail
        if len(p) > 3 and p[3] == "other": dst = SRC["rand"] if kind == "g" else SRC["rii"]          # review control
        P = R.GPrefix(m, ids[:, :-1], dict(src=S_, beta=float(p[2]), dst=dst, gate=p[1],
                                           nin=NIN if p[-1] == "q" else None, own=OWN))          # g:GATE:B:src:q = study phase only
        out = P.answer(ids[:, -1:], max_new, stop); del P; torch.cuda.empty_cache()
        return tok.decode(out, skip_special_tokens=True)
    if kind in ("gpred", "gpe"):   # prediction-gated RII (std/rif.py GPrefix): gpred:B[:src], top-k heads, online
        stop = stop_ids(tok)
        dst = None if len(p) < 3 or p[2] == "all" else SRC["rii"]
        P = R.GPrefix(m, ids[:, :-1], dict(src=SRC["rii"], beta=float(p[1]), dst=dst, gate=kind[1:]))
        out = P.answer(ids[:, -1:], max_new, stop); del P; torch.cuda.empty_cache()
        return tok.decode(out, skip_special_tokens=True)
    if kind in ("h2o", "dola"):    # published training-free baselines (PREREG B): H2O KV eviction after the stream; DoLa decoding
        stop = stop_ids(tok)
        arm_ = dict(mode="h2o", hh=float(p[1]), rr=float(p[2])) if kind == "h2o" else dict(dola=p[1])
        P = R.Prefix(m, ids[:, :-1], arm_); out = P.answer(ids[:, -1:], max_new, stop); del P; torch.cuda.empty_cache()
        return tok.decode(out, skip_special_tokens=True)
    if kind == "win":   # sliding-window baseline (StreamingLLM-style, 4 sinks kept): keys older than W tokens are masked
        R.reset(mode="window", W=int(p[1]), sinks=4, chunk=a.chunk); ans = greedy(ids, max_new); R.reset(); return ans
    if kind == "rec":
        R.reset(mode="recency", slope=float(p[1]), chunk=a.chunk); ans = greedy(ids, max_new); R.reset(); return ans
    if kind == "rech":   # review control: the recency bias of rec, applied in the 16 retrieval heads only
        R.reset(mode="recency", slope=float(p[1]), dst=SRC["rii"], chunk=a.chunk); ans = greedy(ids, max_new); R.reset(); return ans
    if kind == "rechs":  # rech with the first 4 positions (attention sinks) exempt from the penalty, as in the window baseline
        R.reset(mode="recency", slope=float(p[1]), dst=SRC["rii"], psink=4, chunk=a.chunk); ans = greedy(ids, max_new); R.reset(); return ans
    src = SRC[kind]; beta = float(p[1]); dst = None if len(p) < 3 or p[2] == "all" else src
    R.REG["chunk"] = a.chunk
    if "frz" not in p:   # the mechanism as defined: trace keeps accumulating over generated tokens
        stop = stop_ids(tok)
        out = R.generate(m, ids, max_new, stop, src=src, beta=beta, dst=dst, online="split" if "split" in p else True)
        torch.cuda.empty_cache(); return tok.decode(out, skip_special_tokens=True)
    I, Ifin = R.prefill_trace(m, ids, src)
    R.reset(mode="apply", beta=beta, dst=dst, I=I, Ifin=Ifin, chunk=a.chunk)
    ans = greedy(ids, max_new); R.reset(); del I, Ifin; torch.cuda.empty_cache()
    return ans


INSTR = ("\nImportant: each key is updated many times in the stream. Only the most recent (last) update of a key is its current value; "
         "ignore all earlier values of that key.")   # fixed 2026-12-09 for PREREG V, never tuned
arms = a.arms.split(","); rows = []
done = set()
if os.path.exists(a.out):
    rows = json.load(open(a.out))["rows"]; done = {(r["seed"], r["U"], r["arm"], r.get("sample", 0)) for r in rows}
T0 = time.time()
for U in a.updates:
    for seed in a.seeds:
        s = pidata.stream(a.keys, U, seed)
        msgs = [{"role": "user", "content": s["text"] + (INSTR if a.instr else "")}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", **VAR.tmpl_kwargs(tok, a.think)).to(a.device)
        if not torch.is_tensor(ids): ids = ids["input_ids"].to(a.device)
        NIN = R.query_start(tok, tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, a.think)),
                            "What are the current value of each key (", ids)
        OWN = R.own_spec(tok, tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, a.think)), s["text"], ids.cpu(), NIN, **VAR.tmpl_kwargs(tok, a.think)) if "+at" in a.arms else None   # gate part at
        pre = a.prefill.replace("{key}", s["keys"][0])                       # {key}: first key in the list of the prompt
        if pre: ids = torch.cat([ids, torch.tensor([tok.encode(pre, add_special_tokens=False)], device=ids.device, dtype=ids.dtype)], 1)
        mx = a.max_new or (24 * a.keys + 128)
        for si, arm in [(i, x) for i in range(a.nsamp if a.sample else 1) for x in arms]:
            if (seed, U, arm, si) in done: continue
            if a.sample: R.SAMPLE.update(cfg=tuple(a.sample), gen=torch.Generator().manual_seed(1000 * seed + si))
            t0 = time.time(); torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
            ans = run_arm(arm, ids, mx); extra = dict(sample=si) if a.sample else {}
            if torch.cuda.is_available(): extra["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            if a.think:
                extra |= dict(raw=ans, gen_tokens=len(tok(ans, add_special_tokens=False)["input_ids"]), finished="</think>" in ans)
                ans = ans.rsplit("</think>", 1)[1] if "</think>" in ans else ""
            ans = pre + ans; sco = pidata.score(ans, s)
            rows.append(dict(seed=seed, U=U, arm=arm, T=int(ids.shape[1]), **sco, ans=ans, sec=time.time() - t0, **extra))
            print(f"U={U} seed={seed} T={ids.shape[1]} {arm:14s} acc={sco['acc']:.3f} old={sco['old']:.3f} miss={sco['miss']:.3f} "
                  f"({time.time()-t0:.0f}s)" + (f" sample={si}" if a.sample else "") + (f" gen={extra['gen_tokens']} finished={extra['finished']}" if a.think else ""), flush=True)
            os.makedirs(os.path.dirname(a.out), exist_ok=True)
            json.dump(dict(args=vars(a), top=top, rand=rnd, rows=rows), open(a.out, "w"))
print(f"done {time.time()-T0:.0f}s")

"""Cost of RII vs stock attention as the context grows (engineering; PI-format streams, DEV seed 0 only).

For each target length, a PI-LLM stream (46 keys; updates per key chosen to reach the length) is answered by each arm:
  fbase  stock SDPA (std/rif_fast.py, beta 0)        fg  fast RII (sparse gate events)
  base   reference fp32 eager attention (std/rif.py)  g   reference RII (dense trace)
Per arm: wall-clock of prefix processing and of the answer, separately (cuda-synchronised), peak allocated GPU memory, prompt length, and the
strict accuracy of the answer (secondary: DEV data, one stream per length). Reference arms are skipped above --ref-max tokens;
an out-of-memory error is recorded as such."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R, rif_fast as RF, pidata, variants as VAR

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--gate", required=True); ap.add_argument("--beta", type=float, default=80.0); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768, 65536, 131072])
ap.add_argument("--arms", default="fbase,fg,base,g"); ap.add_argument("--ref-max", type=int, default=32768)
ap.add_argument("--max-new", type=int, default=64); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
ap.add_argument("--repeats", type=int, default=1); ap.add_argument("--warmup", type=int, default=0)   # timing repeats; warm-up runs (shortest length, discarded)
a = ap.parse_args(); CUDA = a.device.startswith("cuda")
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device).eval()
nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
STOP = stop_ids(tok)
R.reset()


def set_attn(name):
    for c in {id(m.config): m.config, id(m.config.get_text_config()): m.config.get_text_config()}.values(): c._attn_implementation = name


def build(target):
    U = min(400, max(2, round(24 * target / 6400)))              # ~6.4k tokens per 24 updates of 46 keys (Qwen tokenizer);
    for _ in range(6):                                           # the PI dictionary has 400 values per key: U <= 400 (~107k tokens)
        s = pidata.stream(46, U, 0)
        msgs = [{"role": "user", "content": s["text"]}]
        txt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))
        ids = tok(txt, add_special_tokens=False, return_tensors="pt").input_ids
        if abs(ids.shape[1] - target) / target < 0.08: break
        if U == 400 and ids.shape[1] < target: break               # longest stream the dictionary allows; true T is reported
        U = min(400, max(2, round(U * target / ids.shape[1])))
    nin = R.query_start(tok, txt, "What are the current value of each key (", ids)
    return s, ids.to(a.device), nin, U


res = []
plan = [(min(a.lengths), -1)] * a.warmup + [(t, r) for t in a.lengths for r in range(a.repeats)]   # rep -1 = warm-up, not reported
if CUDA: print("GPU", torch.cuda.get_device_name(0), flush=True)
for target, rep in plan:
    s, ids, nin, U = build(target); T = ids.shape[1]
    for arm in a.arms.split(","):
        if arm in ("base", "g") and T > a.ref_max: continue
        if CUDA: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.time()
        row = dict(target=target, T=T, U=U, arm=arm, rep=rep, gpu=torch.cuda.get_device_name(0) if CUDA else "cpu")
        try:
            if arm == "fbase": set_attn("rif_fast"); P = RF.FastRII(m, ids[:, :-1], None)
            elif arm == "fg":
                set_attn("rif_fast"); P = RF.FastRII(m, ids[:, :-1], dict(src=src, beta=a.beta, dst=src, gate=a.gate, nin=nin))
            elif arm == "base": set_attn("rif"); P = R.Prefix(m, ids[:, :-1], {})
            else: set_attn("rif"); P = R.GPrefix(m, ids[:, :-1], dict(src=src, beta=a.beta, dst=src, gate=a.gate, nin=nin))
            if CUDA: torch.cuda.synchronize()
            t1 = time.time(); out = P.answer(ids[:, -1:], a.max_new, STOP)
            if CUDA: torch.cuda.synchronize()
            t2 = time.time()
            sco = pidata.score(tok.decode(out, skip_special_tokens=True), s)
            row |= dict(prefix_s=t1 - t0, answer_s=t2 - t1, total_s=t2 - t0, peak_gib=torch.cuda.max_memory_allocated() / 2**30 if CUDA else None,
                        acc=sco["acc"], new_tokens=len(out))
            if arm == "fg": row["events"] = int(P.es.numel())
            del P
        except torch.cuda.OutOfMemoryError:
            row |= dict(oom=True, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        R.reset(); RF.freset(); set_attn("rif")
        if CUDA: torch.cuda.empty_cache()
        if rep >= 0: res.append(row)
        print(row, flush=True)
        json.dump(dict(args=vars(a), rows=res), open(a.out, "w"))

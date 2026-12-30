"""StateBench (allenai/state-bench, revision ceb0bbf; Petty, Merrill & Sabharwal 2026) multiple-choice scoring under attention arms.

Each row: `prefix` (instruction, assignment stream, final answer line such as "Final colors:") and five `choices` (the correct final
state and four distractors made by injectively relabelling its values). Score = summed log-probability of each choice's tokens given
the prefix (raw text, no chat template, joiner below); prediction = argmax; accuracy against correct_choice_index.
the benchmark's empty joiner merges tokens across the boundary in several tokenizers, so a single space joins prefix and choice
(clean boundary checked for all formats and the six tokenizers). RII arms: study phase = the prefix up to the start of the final
answer line when the prefix ends with one ("Final colors:"), else the whole prefix (integer-code formats); trace frozen there.

Split (fixed before any data were scored): a row is DEV iff int(sha256(source_example_id)) % 5 == 0, else TEST. All families and
formats derived from one source trace fall in the same split. Rows per (config, stratum, split): sorted by sha256(example_id); first --per.
arms: base | g:GATE:BETA:dst:q (as pi_run.py; dst = src)."""
import argparse, glob, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer, stop_ids
from std import rif as R

DATA = os.environ.get("RII_STATEBENCH", "/path/to/data/statebench/ceb0bbf/data")
JOIN = " "   # prefix-choice joiner (the benchmark allows one; the empty joiner merges tokens across the boundary, e.g. ";a", ":A")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--configs", nargs="+", required=True, help="e.g. cube-painting--aperiodic")
ap.add_argument("--strata", nargs="+", default=["tokens_under_2k", "tokens_4k", "tokens_8k"])
ap.add_argument("--split", required=True, choices=["dev", "test"]); ap.add_argument("--per", type=int, required=True)
ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
ap.add_argument("--max-tokens", type=int, default=20000, help="skip rows whose prefix is longer (counted and reported)")
ap.add_argument("--chunk", type=int, default=0, help="0: 1024 as before, 256 for gpt-oss and Muse")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
if os.environ.get("RIF_AWQ"):
    from std.awq_load import load_awq; m = load_awq(a.model, attn="rif")
else:
    m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")
         else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
dev = m.get_input_embeddings().weight.device
nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); src = {}
for i in flat[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
R.reset()
if a.chunk: R.REG["chunk"] = a.chunk                                    # rows of attention computed at a time (memory only)
elif getattr(m.config.get_text_config(), "model_type", "") in ("gpt_oss", "muse_glimmer_text", "muse_glimmer"): R.REG["chunk"] = 256
print("chunk", R.REG["chunk"], flush=True)


def h(s): return int(hashlib.sha256(str(s).encode()).hexdigest(), 16)


def rows_for(cfg, stratum):
    fs = sorted(glob.glob(f"{DATA}/{cfg}/test__{stratum}-*.parquet"))
    assert fs, (cfg, stratum)
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df = df[[(h(s) % 5 == 0) == (a.split == "dev") for s in df["source_example_id"]]]
    df = df.assign(_k=[h(e) for e in df["example_id"]]).sort_values("_k")
    return df.head(a.per), len(df)


def set_attn(name):
    for c in {id(m.config): m.config, id(m.config.get_text_config()): m.config.get_text_config()}.values(): c._attn_implementation = name


def arm_obj(arm, ids, nin):
    p = arm.split(":"); set_attn("rif")
    if p[0] in ("fbase", "fg"):     # fast path (std/rif_fast.py): stock SDPA base / sparse-event RII
        from std import rif_fast as RF
        set_attn("rif_fast")
        if p[0] == "fbase": return RF.FastRII(m, ids, None)
        assert p[4] == "q", arm
        return RF.FastRII(m, ids, dict(src=src, beta=float(p[2]), dst=R.dst_spec(p[3], src, m.config.get_text_config().num_attention_heads, flat), gate=p[1], nin=nin))
    if arm == "base": return R.Prefix(m, ids, {})
    assert p[0] == "g" and p[4] == "q", arm
    return R.GPrefix(m, ids, dict(src=src, beta=float(p[2]), dst=R.dst_spec(p[3], src, m.config.get_text_config().num_attention_heads, flat), gate=p[1], nin=nin))


arms = a.arms.split(","); out = []; skipped = 0; t0 = time.time()
for cfg in a.configs:
    for stratum in a.strata:
        df, n_avail = rows_for(cfg, stratum)
        print(f"== {cfg} {stratum} {a.split}: {len(df)} of {n_avail}", flush=True)
        for _, r in df.iterrows():
            pre = r["prefix"]; enc = tok(pre, return_offsets_mapping=True)
            pids = enc["input_ids"]; T = len(pids)
            if T > a.max_tokens: skipped += 1; continue
            if pre.rstrip().endswith(":"):                                   # final answer line ("Final colors:"): study phase
                q0 = pre.rstrip().rfind("\n") + 1                          # ends where that line starts
                nin = next(i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > q0 and e > s)
            else: nin = T - 1                                               # no answer line (integer-code): the whole prefix
            opt = []                                                        # except its last token (scored as the suffix start)
            for c in r["choices"]:
                full = tok(pre + JOIN + c)["input_ids"]
                assert full[:T] == pids, ("prefix tokenisation changes at the boundary", cfg, r["example_id"])
                opt.append(full[T:])
            res = dict(example_id=r["example_id"], source_example_id=r["source_example_id"], cfg=cfg, stratum=stratum,
                       complexity=r["complexity"], formatter=r["formatter"], T=T, nin=nin, gold=int(r["correct_choice_index"]),
                       num_variables=int(r["num_variables"]), num_assignments=int(r["num_assignments"]))
            ids = torch.tensor([pids[:-1]], device=dev); last = pids[-1]
            for arm in arms:
                ts = time.time()
                with torch.no_grad():
                    P = arm_obj(arm, ids, nin)
                    lps = []
                    for o in opt:
                        suf = torch.tensor([[last] + o], device=dev)
                        lg = P.answer(suf, 0, set(), logits_only=True)[0, :-1].float()
                        lps.append(float(torch.log_softmax(lg, -1).gather(1, suf[0, 1:, None]).sum()))
                    del P
                R.reset()
                pred = max(range(len(lps)), key=lambda i: lps[i])
                res[arm] = dict(lp=lps, ntok=[len(o) for o in opt], pred=pred, ok=pred == res["gold"], sec=round(time.time() - ts, 2))
            out.append(res)
            print(cfg, stratum, T, {k: int(res[k]["ok"]) for k in arms}, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(dict(args=vars(a), src={str(k): v for k, v in src.items()}, skipped=skipped, rows=out), open(a.out, "w"))
for arm in arms:
    n = len(out); print(arm, f"acc={sum(r[arm]['ok'] for r in out) / max(1, n):.3f} n={n}")
print("skipped (too long):", skipped)

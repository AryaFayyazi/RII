"""Engineering check of a new model family on DEV data only (no test item, no tuning): (1) retrieval-head scores; (2) mechanism off vs the
stock attention of transformers in the deployment dtype: agreement of the next-token choice and largest probability gap at every position of a
full-length dev context; (3) answers of the base model in direct mode, and with low reasoning, for the first dev questions."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std import rif as R, newfam as N, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--heads", required=True)
ap.add_argument("--data", default="/path/to/data/upd/fcfresh/fcfresh_v1.json"); ap.add_argument("--nq", type=int, default=12); ap.add_argument("--device", default="cuda"); ap.add_argument("--nfacts", type=int, default=0); ap.add_argument("--direct-only", type=int, default=0); a = ap.parse_args()
tok = N.AutoTokenizer.from_pretrained(a.model); CUDA = a.device == "cuda"
kw = dict(dtype=torch.bfloat16, attn_implementation="rif")
m = (N.AutoModelForCausalLM.from_pretrained(a.model, device_map="auto", **kw) if os.environ.get("RIF_DEVMAP") else N.AutoModelForCausalLM.from_pretrained(a.model, **kw).to(a.device)).eval()
print("loaded; GiB", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())], flush=True)
tc = m.config.get_text_config(); sc = R.induction_scores(m, tc.num_hidden_layers, device=a.device).cpu(); torch.save(sc, a.heads); H = sc.shape[1]
top = [(int(i) // H, int(i) % H, round(float(sc.flatten()[i]), 3)) for i in sc.flatten().argsort(descending=True)[:16]]
print("shape", tuple(sc.shape), "top16", top, "layer types", sorted({tc.layer_types[l] for l, _, _ in top}), flush=True)
c = [c for c in json.load(open(a.data))["contexts"] if c["split"] == "dev"][0]
ctx = "\n".join(f"{n + 1}. {f}" for n, f in enumerate(c["facts"][:a.nfacts or None]))
Q = "\n\nThe facts are numbered; a larger number means a newer fact. Using only these facts, answer with a short phrase only.\nQuestion: "
FAM = N.family(tok)


def enc(q, direct=True):
    """Direct answer as in the test runners; otherwise the lowest reasoning the model documents (families of std/newfam.py) or its thinking mode."""
    kw = dict(direct=direct) if FAM else VAR.tmpl_kwargs(tok, int(not direct))
    i = tok.apply_chat_template([{"role": "user", "content": ctx + Q + q}], add_generation_prompt=True, return_tensors="pt", **kw)
    return (i if torch.is_tensor(i) else i["input_ids"]).to(a.device)




def impl(x):
    for g in {id(m.config): m.config, id(tc): tc}.values(): g._attn_implementation = x


res = dict(top=top, qs=[])
with torch.no_grad():
    ids = enc(c["qs"][0]["q"]); lm = R._lmh(m); out = {}
    REFS = ("eager",) if tc.model_type == "gpt_oss" else ("eager", "sdpa")           # gpt-oss: its sink slot exists only in the eager path
    for name in ("rif",) + REFS:
        impl(name); R.reset(chunk=256); CUDA and torch.cuda.reset_peak_memory_stats()
        try: out[name] = m.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        except torch.cuda.OutOfMemoryError: print(name, "out of memory at", ids.shape[1]); out[name] = None
        print(name, "T", ids.shape[1], "peak GiB", [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())], flush=True); torch.cuda.empty_cache()
    for ref in REFS:
        if out[ref] is None or out["rif"] is None: continue
        same = []; gap = []
        for s in range(0, ids.shape[1], 256):
            p, q = (torch.softmax(lm(out[k][:, s:s + 256]).float(), -1)[0] for k in ("rif", ref)); same.append((p.argmax(-1) == q.argmax(-1)).float()); gap.append((p - q).abs().amax(-1))
        res["vs_" + ref] = dict(agree=float(torch.cat(same).mean()), gap_mean=float(torch.cat(gap).mean())); print("rif vs", ref, res["vs_" + ref], flush=True)
    impl("rif"); del out; torch.cuda.empty_cache(); st = N.stop_ids(tok)
    for x in c["qs"][:a.nq]:
        row = dict(q=x["q"], gold=x["gold"], olds=x["olds"], conflict=x["conflict"])
        for mode, mx in (("direct", 16), ("low reasoning", 400))[:1 if a.direct_only else 2]:
            i = enc(x["q"], mode == "direct"); t = time.time(); P = R.Prefix(m, i[:, :-1], {}); row[mode] = tok.decode(P.answer(i[:, -1:], mx, st if mode == "direct" else {tok.eos_token_id})); del P
            row[mode + " sec"] = round(time.time() - t, 1); torch.cuda.empty_cache()
        print(json.dumps(row), flush=True); res["qs"].append(row)
json.dump(res, open(a.out, "w"), indent=1); print("SMOKE_DONE")

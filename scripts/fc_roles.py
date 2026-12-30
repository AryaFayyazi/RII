"""Exploratory (DEV only): where does U's frozen trace land, by token role, on lexical (FC-fresh v1 dev) vs paraphrased (FC-para
dev) updates? Same prompt as fcfresh_run.py (constants read from it). For every conflict slot (relation, subject) of a context, the
earlier fact(s) are OLD and the last is NEW; their tokens are labelled subject / relation words / value (object) by character
offsets; tokens of static facts are STATIC; everything else (template, serial numbers, sinks) OTHER. Reports the total trace mass
and the mean trace per token of each role (sum over the context of Ifin), per dataset and model."""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, rif_fast as RF, fcfresh as FC, variants as VAR

src_txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fcfresh_run.py")).read()
G = {}
for name in ("SYSTEM", "MEMO", "QUERY", "TS"):                         # multi-line assignments: take the full statement
    m = re.search(rf"^{name} = (\(.*?\)|\".*?\")\n", src_txt, re.S | re.M); G[name] = eval(m.group(1))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--gate", required=True)
ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
ap.add_argument("--ctx", type=int, nargs="*", default=None)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif_fast").to(a.device).eval()
nH = m.config.get_text_config().num_attention_heads
flat = torch.load(a.heads).flatten().argsort(descending=True); src = {}
for i in flat[:16]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
PARA = None
out = {}
for path in a.data:
    D = json.load(open(path)); para = D.get("para")
    pr = [re.compile("^" + re.escape(p).replace(r"\{s\}", "(?P<s>.+)").replace(r"\{o\}", "(?P<o>.+)") + r"\.?$") for p in para] if para else []
    agg = {}
    for c in [c for c in D["contexts"] if c["split"] == "dev" and (a.ctx is None or c["id"] in a.ctx)]:
        slots = {}
        for n, f in enumerate(c["facts"]):
            p = FC.parse(f)
            if p is None:
                for r_, rx in enumerate(pr):
                    mm = rx.match(f[0].lower() + f[1:]) or rx.match(f)
                    if mm: p = (r_, mm.group("s"), mm.group("o")); break
            if p: slots.setdefault((p[0], p[1].lower()), []).append((n, p[1], p[2]))
        lines = [f"{n + 1}. {f}" for n, f in enumerate(c["facts"])]
        chunks, cur, k_ = [], [], 0
        for l in lines:
            k = len(tok.encode(l, add_special_tokens=False))
            if k_ + k > 4096 and cur: chunks.append(" ".join(cur)); cur, k_ = [], 0
            cur.append(l); k_ += k
        if cur: chunks.append(" ".join(cur))
        memory = "\n".join(G["MEMO"].format(time_stamp=G["TS"], context=x) for x in chunks).strip()
        msgs = [{"role": "system", "content": G["SYSTEM"]}, {"role": "user", "content": memory + "\n" + G["QUERY"].format(question="Q")}]
        full = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))
        pre = full[:full.index("Pretend you are a knowledge management system")]
        enc = tok(pre, add_special_tokens=False, return_offsets_mapping=True); ids = torch.tensor([enc["input_ids"]], device=a.device)
        role = ["other"] * len(enc["input_ids"]); spans = []
        pos = 0
        for n, f in enumerate(c["facts"]):                              # character span of each fact line in pre
            s0 = pre.index(f"{n + 1}. {f}", pos) + len(f"{n + 1}. "); pos = s0 + len(f); spans.append((s0, pos))
        lab = {}
        for key, facts in slots.items():
            for idx, (n, s, o) in enumerate(facts):
                kind = "static" if len(facts) == 1 else ("new" if idx == len(facts) - 1 else "old")
                f0, f1 = spans[n]; text = pre[f0:f1]
                tl = text.lower(); so = tl.index(s.lower()); oo = tl.rindex(o.lower())
                for ci in range(f0, f1):
                    r_ = ("subj" if so <= ci - f0 < so + len(s) else "val" if oo <= ci - f0 < oo + len(o) else "rel")
                    lab[ci] = kind if kind == "static" else f"{kind}_{r_}"
        for t, (s0, e0) in enumerate(enc["offset_mapping"]):
            ls = {lab[ci] for ci in range(s0, e0) if ci in lab}
            if ls: role[t] = sorted(ls)[0]
        P = RF.FastRII(m, ids, dict(src=src, beta=80.0, dst=src, gate=a.gate, nin=ids.shape[1]))
        I = P.Ifin.float().cpu(); del P; R.reset(); RF.freset(); torch.cuda.empty_cache() if a.device.startswith("cuda") else None
        for t, r_ in enumerate(role):
            x = agg.setdefault(r_, [0.0, 0]); x[0] += float(I[t]); x[1] += 1
        print(path.split("/")[-1], c["id"], "T", ids.shape[1], "conflict slots", sum(len(v) > 1 for v in slots.values()), flush=True)
    tot = sum(v[0] for v in agg.values())
    out[path] = {k: dict(mass=v[0] / tot, per_token=v[0] / v[1], n_tok=v[1]) for k, v in agg.items()}
    print(path.split("/")[-1]); [print(f"  {k:10s} share {v['mass']:.3f}  per-token {v['per_token']:.4f}  tokens {v['n_tok']}") for k, v in sorted(out[path].items())]
json.dump(dict(args=vars(a), src={str(k): v for k, v in src.items()}, roles=out), open(a.out, "w"), indent=1)

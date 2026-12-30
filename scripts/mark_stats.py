"""Development diagnosis (dev data only): what does each source of cue information mark? One plain forward pass per text; the gate is then applied with
model   surprisal of the model (method of record)      cx   rarity of the token in the text read so far      cn   min(model, cx)
ng      -log p of an n-gram model learned online from the text itself (orders 0..5, p_k = (count + p_{k-1}) / (context count + 1), p_{-1} = 1 / 2^17)      nm   min(model, ng)
Texts: FC-Fresh dev (objects of overridden facts / of the facts that replace them / tokens of all other facts), PI-LLM dev (values), HotpotQA dev (all tokens).
plain, asst   surprisal when the same model reads the same tokens as a document without roles, or in its own turn (a second plain pass); *_ng   min with ng
Reported: share of tokens (objects, values: spans) with at least 1 nat of inhibition at beta 80, and the mean inhibition in nats.
Usage: mark_stats.py --model M --heads H --out F [--fc 0] [--pi 0] [--hot 20] [--keys 46] [--U 24]"""
import argparse, collections, json, os, random, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, pidata, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--fc", type=int, nargs="*", default=[0]); ap.add_argument("--pi", type=int, nargs="*", default=[0]); ap.add_argument("--hot", type=int, default=20); ap.add_argument("--keys", type=int, default=46); ap.add_argument("--U", type=int, default=24)
ap.add_argument("--gate", default="ci30d4+frz+csk4"); ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="bfloat16"); a = ap.parse_args(); tok = AutoTokenizer.from_pretrained(a.model); BETA = 80
kw = dict(dtype=getattr(torch, a.dtype), attn_implementation="rif")
if os.environ.get("RIF_AWQ"):   # 4-bit checkpoint (std/awq_load.py), as in the other runners
    from std.awq_load import load_awq_llama; m = load_awq_llama(a.model, attn="rif")
else: m = (AutoModelForCausalLM.from_pretrained(a.model, device_map="auto", **kw) if os.environ.get("RIF_DEVMAP") else AutoModelForCausalLM.from_pretrained(a.model, **kw).to(a.device)).eval()
dev = m.get_input_embeddings().weight.device; nH = m.config.get_text_config().num_attention_heads; src = {}
for i in torch.load(a.heads).flatten().argsort(descending=True)[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)


SUR = collections.defaultdict(list)                       # surprisal per text and source: (mean nats, median nats of ';' ':' '.' tokens)


@torch.no_grad()
def reread(ids, a0, b0, head):
    """Surprisal of the study tokens ids[a0:b0] when the SAME model reads the same tokens after another header (token ids `head`) instead of the user turn."""
    x = torch.cat([torch.tensor([head], device=ids.device, dtype=ids.dtype), ids[:, a0:b0]], 1); n = len(head)
    h = m.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state.to(ids.device); s = R._surprisal(h, x, R._lmh(m)).float()[:, n:]
    return s


def headers():
    """plain: the first token of the templated prompt only (a document without roles); asst: the empty user turn and the opened assistant turn of the template."""
    t = tok.apply_chat_template([{"role": "user", "content": ""}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0)); e = tok(t, add_special_tokens=False)["input_ids"]; return dict(plain=e[:1], asst=e)


@torch.no_grad()
def marks(text, q):
    """-> offsets, {source: trace of every token} for the user message text whose question starts at q."""
    t = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0)); enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([enc["input_ids"]], device=dev); T = ids.shape[1]; nin = R.query_start(tok, t, q, ids)
    R.reset(mode="collect", src=src, acc=torch.zeros(1, T, T, device=dev)); h = m.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state.to(dev); acc = R.REG["acc"]; R.reset()
    acc.div_(sum(len(v) for v in src.values())); acc[:, T - 1] = 0; acc[:, nin:] = 0; mod = R._surprisal(h, ids, R._lmh(m)).float(); cx = R._ctx_info(ids); ng = R._ng_info(ids); out = {}
    c0 = t.index(text[:60]); n0 = next(i for i, (b, e) in enumerate(enc["offset_mapping"]) if b >= c0 and e > b); alt = {}
    for nm, hd in headers().items(): alt[nm] = mod.clone(); alt[nm][:, n0:nin] = reread(ids, n0, nin, hd); alt[nm][:, n0] = mod[:, n0]
    tm = [i for i in range(n0, nin) if t[slice(*enc["offset_mapping"][i])].strip() in (";", ":", ".", ",")]
    for nm, s_ in dict(model=mod, ng=ng, **alt).items(): v = s_[0, n0:nin].cpu().numpy(); SUR[nm].append((float(v.mean()), float(np.median(s_[0, tm].cpu().numpy()))))
    for nm, s in dict(model=mod, cx=cx, cn=torch.minimum(mod, cx), ng=ng, nm=torch.minimum(mod, ng), **alt, plain_ng=torch.minimum(alt["plain"], ng), asst_ng=torch.minimum(alt["asst"], ng)).items():
        R._SURP["s"] = s[:, :nin]; g = acc.clone(); R._gate_rows(g[:, :T - 1], 0, ids, h, R._lmh(m), a.gate); out[nm] = g[0].sum(0).float().cpu().numpy()
    return t, enc["offset_mapping"], out, nin


ACC = collections.defaultdict(list)
def add(kind, off, tr, spans):
    for lo, hi in spans:
        ix = [i for i, (b, e) in enumerate(off) if b < hi and e > lo]
        for nm, v in tr.items(): ACC[kind, nm].append(float(v[ix].sum()) * BETA)


def show():
    print("SURPRISAL mean nats per token / median of punctuation", {k: f"{np.mean([x[0] for x in v]):.2f} / {np.mean([x[1] for x in v]):.3f}" for k, v in SUR.items()}, flush=True)
    for k in dict.fromkeys(k for k, _ in ACC): print(k, "n", len(ACC[k, "model"]), {nm: f"{np.mean(np.array(v) >= 1):.3f} / {np.mean(v):.1f}" for (kk, nm), v in ACC.items() if kk == k}, flush=True)
    json.dump({f"{k}|{nm}": v for (k, nm), v in ACC.items()} | {"surprisal": dict(SUR)}, open(a.out, "w"))


D = json.load(open("/path/to/data/upd/fcfresh/fcfresh_v1.json"))["contexts"]
for c in [c for c in D if c["split"] == "dev" and c["id"] in a.fc]:
    text = " ".join(f"{n + 1}. {f}" for n, f in enumerate(c["facts"])) + "\nPretend you are a knowledge management system."; t, off, tr, nin = marks(text, "Pretend you are"); F = set(c["facts"]); used = set(); old, new = [], []
    for q in c["qs"]:
        for o in q["olds"]:
            for f in c["facts"]:
                if f.endswith(" " + o + ".") and f[:-len(o) - 1] + q["gold"] + "." in F:
                    g = f[:-len(o) - 1] + q["gold"] + "."; used |= {f, g}
                    p = t.index(". " + f) + 2 + len(f) - 1; old.append((p - len(o), p)); p = t.index(". " + g) + 2 + len(g) - 1; new.append((p - len(q["gold"]), p))
    rest = [(t.index(". " + f) + 2, t.index(". " + f) + 2 + len(f)) for f in c["facts"] if f not in used]
    add("FC overridden objects", off, tr, sorted(set(old))); add("FC latest objects", off, tr, sorted(set(new)))
    add("FC other facts, tokens", off, tr, [off[i] for lo, hi in rest for i in range(len(off)) if off[i][0] < hi and off[i][1] > lo]); show()
for s0 in a.pi:
    s = pidata.stream(a.keys, a.U, s0); t, off, tr, nin = marks(s["text"], "What are the current value of each key ("); old, new = [], []
    for k in s["keys"]:
        pos = 0
        for u, v in enumerate(s["hist"][k]):
            p = t.index(f"{k}: {v}; ", pos)
            while t[p - 2:p] not in ("; ", "\n\n"): p = t.index(f"{k}: {v}; ", p + 1)
            pos = p + 1; (new if u == a.U - 1 else old).append((p + len(k) + 2, p + len(k) + 2 + len(v)))
    add("PI outdated values", off, tr, old); add("PI latest values", off, tr, new); show()
if a.hot:
    df = pd.read_parquet("/models/datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00000-of-00002.parquet")
    for i in random.Random(0).sample(range(len(df)), a.hot):
        r = df.iloc[i]; text = "\n\n".join(f"{x}: {''.join(y)}" for x, y in zip(r["context"]["title"], r["context"]["sentences"])) + f"\n\nQuestion: {r['question']}\nAnswer with a short phrase only."
        t, off, tr, nin = marks(text, "Question: "); add("HotpotQA tokens", off, tr, [x for x in off[4:nin] if x[1] > x[0]])
    show()

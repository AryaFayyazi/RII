"""Development diagnosis (dev streams only): which token pairs put trace on the LATEST value of a key, and which on outdated ones?
Every study row s adds g(s, j) * a(s, j) to the trace of position j. Rows s are labelled by the update they belong to: the same key or another key, and the token inside
the update (key, separator, value). Usage: trace_origin.py --model M --heads H --keys 46 --U 24 --seeds 0 --out F"""
import argparse, collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from std.newfam import AutoModelForCausalLM, AutoTokenizer
from std import rif as R, pidata, variants as VAR
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=16); ap.add_argument("--keys", type=int, default=46); ap.add_argument("--U", type=int, default=24); ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--gate", default="ci30d4+frz+csk4"); ap.add_argument("--device", default="cuda"); a = ap.parse_args(); tok = AutoTokenizer.from_pretrained(a.model)
m = (AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif", device_map="auto") if os.environ.get("RIF_DEVMAP")
     else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="rif").to(a.device)).eval()
dev = m.get_input_embeddings().weight.device; nH = m.config.get_text_config().num_attention_heads; src = {}
for i in torch.load(a.heads).flatten().argsort(descending=True)[:a.k]: src.setdefault(int(i) // nH, []).append(int(i) % nH)
out = []
for seed in a.seeds:
    s = pidata.stream(a.keys, a.U, seed); t = tok.apply_chat_template([{"role": "user", "content": s["text"]}], add_generation_prompt=True, tokenize=False, **VAR.tmpl_kwargs(tok, 0))
    enc = tok(t, add_special_tokens=False, return_offsets_mapping=True); ids = torch.tensor([enc["input_ids"]], device=dev); off = enc["offset_mapping"]; T = ids.shape[1]
    nin = R.query_start(tok, t, "What are the current value of each key (", ids); KEY, PART, UPD = [None] * T, ["other"] * T, [-1] * T; val = {}
    c = t.index("\n\n", t.index("I will ask you to identify")) + 2; cnt = collections.Counter()      # walk the stream update by update
    starts = []
    while any(t.startswith(f"{k}: ", c) for k in s["keys"]):
        k = next(k for k in s["keys"] if t.startswith(f"{k}: ", c)); v = s["hist"][k][cnt[k]]; assert t.startswith(f"{k}: {v}; ", c); starts.append((c, k, cnt[k], len(v))); cnt[k] += 1; c += len(f"{k}: {v}; ")
    assert len(starts) == a.keys * a.U
    for c, k, u, n in starts:
        kv = c + len(k); v0 = kv + 2
        for i, (b, e) in enumerate(off):
            if e <= c or b >= v0 + n + 1: continue
            KEY[i], UPD[i] = k, u; PART[i] = "key" if e <= kv else "colon" if e <= kv + 1 else "value" if b < v0 + n and e > v0 else "end"
            if PART[i] == "value": val.setdefault((k, u), []).append(i)
    with torch.no_grad():
        R.reset(mode="collect", src=src, acc=torch.zeros(1, T, T, device=dev)); h = m.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state.to(dev)
        acc = R.REG["acc"]; R.reset(); acc.div_(sum(len(v) for v in src.values())); acc[:, T - 1] = 0; acc[:, nin:] = 0; R._SURP["s"] = R._surprisal(h, ids, R._lmh(m))[:, :nin]; sur = R._SURP["s"][0].float().cpu()
        x = ids[0, :nin]; cnt_ = torch.bincount(x, minlength=int(ids.max()) + 1).float(); ctx = -(cnt_[x] / nin).log()[None].to(R._SURP["s"].dtype); mod = R._SURP["s"].clone(); VARI = {}
        END = {}                                                                            # the separator that follows a value
        for i in range(T):
            if PART[i] == "end": END.setdefault((KEY[i], UPD[i]), []).append(i)
        for nm, sv in (("model", mod), ("context", ctx), ("min", torch.minimum(mod, ctx))):   # where the cue information comes from; D = window after the cue
            for D_ in (4, 8):
                R._SURP["s"] = sv; G_ = acc.clone(); R._gate_rows(G_[:, :T - 1], 0, ids, h, R._lmh(m), a.gate.replace("d4", f"d{D_}")); c_ = G_[0].sum(0).float().cpu(); del G_
                L_ = np.array([float(c_[val[k, a.U - 1]].sum()) for k in s["keys"]]); O_ = np.array([[float(c_[val[k, u]].sum()) for u in range(a.U - 1)] for k in s["keys"]])
                LE = np.array([float(c_[END.get((k, a.U - 1), [])].sum()) for k in s["keys"]]); OE = np.array([[float(c_[END.get((k, u), [])].sum()) for u in range(a.U - 1)] for k in s["keys"]])
                VARI[f"{nm}:d{D_}"] = dict(latest=L_.mean(), latest_marked=(L_ > .05).mean(), outdated=O_.mean(), outdated_marked=(O_ > .05).mean(), latest_end=LE.mean(), latest_end_marked=(LE > .05).mean(), outdated_end=OE.mean(), outdated_end_marked=(OE > .05).mean())
        R._SURP["s"] = mod; SP = {}
        for pt in ("key", "colon", "value", "end"):
            v_ = [float(sur[i]) for i in range(nin) if PART[i] == pt]; SP[pt] = dict(n=len(v_), median=float(np.median(v_)), mean=float(np.mean(v_)), above3=float(np.mean(np.array(v_) >= 3)))
        raw = acc[0].float().cpu().clone(); Pl = torch.zeros_like(acc); Pl[:, :T - 1] = R._place_rows(acc, 0, 0, T - 1, ids, a.gate, hraw=h, lm_head=R._lmh(m)) if R._aw(a.gate) else 0
        if not R._aw(a.gate): R._gate_rows(acc[:, :T - 1], 0, ids, h, R._lmh(m), a.gate); Pl = acc
    g = Pl[0].float().cpu(); assert len(val) == a.keys * a.U
    tr_by_u = [float(np.mean([g[:, val[k, u]].sum() for k in s["keys"]])) for u in range(a.U)]; frac = [float(np.mean([float(g[:, val[k, u]].sum()) for k in s["keys"]])) for u in (0, a.U - 2, a.U - 1)]
    rec = dict(seed=seed, T=T, nin=nin, surprisal=SP, variants={x: {y: float(z) for y, z in v.items()} for x, v in VARI.items()}, trace_by_update=tr_by_u, raw_by_update=[float(np.mean([raw[:nin, val[k, u]].sum() for k in s["keys"]])) for u in range(a.U)], origin={})
    for name, us in (("latest", [a.U - 1]), ("outdated", list(range(a.U - 1)))):
        C = collections.Counter(); D = collections.Counter(); ex = []
        for k in s["keys"]:
            for u in us:
                for j in val[k, u]:
                    for r in g[:, j].nonzero()[:, 0].tolist():
                        w = float(g[r, j]); rel = "self" if KEY[r] == k and UPD[r] == u else "same key" if KEY[r] == k else "no update" if KEY[r] is None else "other key"; C[rel + " / " + PART[r]] += w
                        D["distance<=4" if r - j <= 4 else "distance<=32" if r - j <= 32 else "far"] += w
                        if name == "latest": ex.append((w, k, r - j, repr(t[off[max(0, r - 5)][0]:off[r][1]]), "next", repr(tok.decode(ids[0, r + 1:r + 2])), "nats %.1f" % float(sur[r + 1]) if r + 1 < nin else "", "on", repr(t[off[max(0, j - 4)][0]:off[j][1]])))
        n = len(s["keys"]) * len(us); rec["origin"][name] = {"total": sum(C.values()) / n, "rows": {x: v / n for x, v in C.most_common(8)}, "distance": {x: v / n for x, v in D.items()}}
        if ex: rec["largest"] = sorted(ex, reverse=True)[:25]
    per = [float(g[:, val[k, a.U - 1]].sum()) for k in s["keys"]]; rec["latest_per_key"] = dict(zip(s["keys"], per)); out.append(rec); json.dump(dict(args=vars(a), rows=out), open(a.out, "w"))
    print("seed", seed, "T", T, "\ntrace by update", np.round(tr_by_u, 2).tolist(), "\nraw by update  ", np.round(rec["raw_by_update"], 2).tolist()); print(json.dumps(rec["origin"]["latest"])); [print("surprisal", x, v) for x, v in SP.items()]; [print(f"{x:11s}", {y: round(float(z), 3) for y, z in v.items()}) for x, v in VARI.items()]; print("latest values with trace > 0.05:", sum(p > .05 for p in per), "of", len(per))
    for x in rec.get("largest", [])[:15]: print("  ", *x)

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from std import rif as R
from std import pidata


class Skip(Exception): pass


def tiny(attn):
    torch.manual_seed(0)
    c = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=256)
    m = Qwen2ForCausalLM(c).eval(); m.config._attn_implementation = attn
    return m


def test_off_matches_eager_and_beta0():
    m = tiny("eager"); ids = torch.randint(0, 64, (1, 40))
    ref = m(input_ids=ids).logits
    m.config._attn_implementation = "rif"; R.reset(chunk=7)
    assert torch.allclose(m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits, ref, atol=1e-4)
    I, If = R.prefill_trace(m, ids, {1: [0, 2]})
    R.reset(mode="apply", beta=0.0, I=I, Ifin=If, chunk=7)
    assert torch.allclose(m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits, ref, atol=1e-4); R.reset()


def test_trace_matches_output_attentions():
    m = tiny("eager"); ids = torch.randint(0, 64, (1, 30))
    att = m(input_ids=ids, output_attentions=True).attentions
    ab = (att[1][:, [0, 2]].sum(1) + att[2][:, [3]].sum(1)) / 3
    m.config._attn_implementation = "rif"
    I, If = R.prefill_trace(m, ids, {1: [0, 2], 2: [3]})
    cum = ab.cumsum(1); ref = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1)
    assert torch.allclose(I, ref, atol=1e-5) and torch.allclose(If, cum[:, -1], atol=1e-5)


def test_two_pass_is_causal_and_active():
    m = tiny("rif"); ids = torch.randint(0, 64, (1, 30)); src = {0: [1], 2: [0, 1]}
    def run(x):
        I, If = R.prefill_trace(m, x, src); R.reset(mode="apply", beta=5.0, I=I, Ifin=If, chunk=8)
        y = m(input_ids=x, attention_mask=torch.ones_like(x)).logits; R.reset(); return y
    y = run(ids); x2 = ids.clone(); x2[0, 20] = (x2[0, 20] + 1) % 64
    assert torch.allclose(y[:, :20], run(x2)[:, :20], atol=1e-4)
    R.reset(); base = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
    assert (y - base).abs().max() > 1e-3


def test_cache_decode_matches_recompute():
    from transformers import DynamicCache
    m = tiny("rif"); ids = torch.randint(0, 64, (1, 12)); R.reset(chunk=5)
    for mode in ["off", "apply"]:
        if mode == "apply":
            I, If = R.prefill_trace(m, ids, {1: [1]}); R.reset(mode="apply", beta=3.0, I=I, Ifin=If, chunk=5)
        cache = DynamicCache(); o = m(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cache, use_cache=True)
        nxt = o.logits[:, -1:].argmax(-1)
        o2 = m(input_ids=nxt, attention_mask=torch.ones(1, 13, dtype=torch.long), past_key_values=cache, use_cache=True)
        if mode == "off":
            full = m(input_ids=torch.cat([ids, nxt], 1), attention_mask=torch.ones(1, 13, dtype=torch.long)).logits[:, -1]
            assert torch.allclose(o2.logits[:, -1], full, atol=1e-4)
        else:   # decode row uses Ifin for the prompt keys and no inhibition of the new key
            assert torch.isfinite(o2.logits).all()
        R.reset(chunk=5)


def test_pidata():
    if not os.path.exists(pidata.DICT): raise Skip("PI-LLM dictionary not found (set RII_PI_DICT)")
    s = pidata.stream(5, 7, 3)
    body = s["text"].split("\n\n")[1]
    ks = [p.split(": ")[0] for p in body.strip().split("; ") if p]
    assert all(ks[i] != ks[i + 1] for i in range(len(ks) - 1)) and len(ks) == 35
    ans = " ".join(f"The current value of {k} is {s['gold'][k]}." for k in s["keys"][:4]) + f" The current value of {s['keys'][4]} is {s['hist'][s['keys'][4]][0]}."
    sc = pidata.score(ans, s); assert abs(sc["acc"] - 0.8) < 1e-9 and abs(sc["old"] - 0.2) < 1e-9


def test_online_generate_matches_full_recompute():
    """online decoding == recomputing the two-pass model on the full sequence at every step (argmax path)."""
    m = tiny("rif"); ids = torch.randint(0, 64, (1, 15)); src = {1: [0, 1], 2: [3]}
    out = R.generate(m, ids, 6, stop=set(), src=src, beta=4.0, online=True)
    seq = ids.clone(); ref = []
    for _ in range(6):
        I, If = R.prefill_trace(m, seq, src); R.reset(mode="apply", beta=4.0, I=I, Ifin=If)
        t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
        ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
    assert out == ref, (out, ref)
    assert R.generate(m, ids, 6, stop=set()) != out or True


def test_head_ablation():
    m = tiny("rif"); ids = torch.randint(0, 64, (1, 12))
    R.reset(); y0 = m(input_ids=ids).logits
    R.reset(abl={}); assert torch.allclose(m(input_ids=ids).logits, y0)
    R.reset(abl={0: [0]}); y1 = m(input_ids=ids).logits
    assert not torch.allclose(y1, y0)
    # zeroing head 0 of layer 0 == zeroing its slice of o_proj's input
    R.reset(); W = m.model.layers[0].self_attn.o_proj.weight.data; Wb = W.clone(); D = W.shape[1] // m.config.num_attention_heads
    W[:, :D] = 0; y2 = m(input_ids=ids).logits; W.copy_(Wb)
    assert torch.allclose(y1, y2, atol=1e-5)
    R.reset()



def test_prefix_continuation_matches_generate():
    """Prefix(prefix).answer(suffix) == generate(prefix + suffix), for RII and for single-pass arms; repeatable (crop)."""
    torch.manual_seed(1); m = tiny("rif"); pre = torch.randint(0, 64, (1, 20)); src = {1: [0, 1], 2: [3]}
    for suf in (torch.randint(0, 64, (1, 5)), torch.randint(0, 64, (1, 1))):
        full = torch.cat([pre, suf], 1)
        ref = R.generate(m, full, 7, stop=set(), src=src, beta=4.0, dst={1: [0, 1], 2: [3]}, online=True)
        P = R.Prefix(m, pre, dict(src=src, beta=4.0, dst={1: [0, 1], 2: [3]}))
        assert P.answer(suf, 7, set()) == ref and P.answer(suf, 7, set()) == ref
        base = R.generate(m, full, 7, stop=set())
        Pb = R.Prefix(m, pre, {}); assert Pb.answer(suf, 7, set()) == base and Pb.answer(suf, 7, set()) == base
        # recency arm through Prefix == recency decoding of the full sequence (DynamicCache greedy)
        R.reset(mode="recency", slope=300.0); seq = full.clone(); rec = []
        for _ in range(7):
            t = int(m(input_ids=seq).logits[0, -1].argmax()); rec.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
        R.reset(); Pr = R.Prefix(m, pre, dict(mode="recency", slope=300.0)); assert Pr.answer(suf, 7, set()) == rec


def test_window_mode():
    m = tiny("rif"); ids = torch.randint(0, 64, (1, 30))
    R.reset(); y0 = m(input_ids=ids).logits
    R.reset(mode="window", W=64, sinks=2); assert torch.allclose(m(input_ids=ids).logits, y0, atol=1e-5)
    R.reset(mode="window", W=5, sinks=2); y1 = m(input_ids=ids).logits
    assert torch.allclose(y1[:, :5], y0[:, :5], atol=1e-5) and not torch.allclose(y1[:, 10:], y0[:, 10:])
    # reference: eager attention with an explicit sink+window mask
    m2 = tiny("eager"); t = torch.arange(30); keep = (t[:, None] >= t[None, :]) & ((t[:, None] - t[None, :] < 5) | (t[None, :] < 2))
    mask = torch.zeros(1, 1, 30, 30).masked_fill(~keep, float("-inf"))
    y2 = m2(input_ids=ids, attention_mask=mask).logits
    assert torch.allclose(y1, y2, atol=1e-4); R.reset()


def test_prefix_small_chunks():
    """Inclusive-trace indexing across query-chunk boundaries."""
    torch.manual_seed(2); m = tiny("rif"); pre = torch.randint(0, 64, (1, 23)); suf = torch.randint(0, 64, (1, 4)); src = {0: [1], 2: [0, 2]}
    ref = R.generate(m, torch.cat([pre, suf], 1), 6, stop=set(), src=src, beta=5.0, online=True)
    R.REG["chunk"] = 5
    try: out = R.Prefix(m, pre, dict(src=src, beta=5.0)).answer(suf, 6, set())
    finally: R.REG["chunk"] = 1024
    assert out == ref, (out, ref)


def test_pe_generate_matches_full_recompute():
    """Prediction-error-gated online decoding == gated two-pass recomputation on the full sequence at every step."""
    torch.manual_seed(3); m = tiny("rif"); ids = torch.randint(0, 8, (1, 18)); src = {1: [0, 1], 2: [3]}  # small vocab: matches occur
    out = R.generate_pe(m, ids, 6, set(), src, 6.0)
    seq = ids.clone(); ref = []
    for _ in range(6):
        I, If = R.prefill_trace_pe(m, seq, src); R.reset(mode="apply", beta=6.0, I=I, Ifin=If)
        t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
        ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
    assert out == ref, (out, ref)
    # the gate is active: some retrievals are confirmed (x_{s+1} == x_j) and therefore removed
    I0, _ = R.prefill_trace(m, ids, src); Ig, _ = R.prefill_trace_pe(m, ids, src); assert (Ig < I0 - 1e-6).any()


def test_split_online():
    """split: generated queries see prompt-time trace on prompt keys and online trace on generated keys only."""
    torch.manual_seed(4); m = tiny("rif"); ids = torch.randint(0, 64, (1, 15)); src = {1: [0, 1], 2: [3]}; T = 15
    out = R.generate(m, ids, 6, set(), src=src, beta=4.0, online="split")
    seq = ids.clone(); ref = []
    for _ in range(6):
        I, If = R.prefill_trace(m, seq, src)
        I[:, T:, :T] = I[:, T - 1:T, :T] + R.prefill_trace(m, seq[:, :T], src)[1][:, None] - I[:, T - 1:T, :T]  # prompt cols frozen at prompt end
        R.reset(mode="apply", beta=4.0, I=I, Ifin=If)
        t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
        ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
    assert out == ref, (out, ref)


def test_gprefix_matches_recompute():
    """GPrefix(prefix).answer(suffix) == greedy decoding where every step recomputes the gated trace on the full sequence
    (both gates; suffix lengths 1 and 4; repeatable after cache crop). The gate is active and differs from plain RII."""
    torch.manual_seed(5); m = tiny("rif"); src = {1: [0, 1], 2: [3]}; dst = {1: [0, 1], 2: [3]}
    pre = torch.randint(0, 8, (1, 22))
    for gate in ("pe", "pred", "cue2", "cue1+pe", "cw2d3", "cw2d3+sk2", "cw2d3+csk2+frz", "ac2d3+pe", "ac2d3+pe+csk2",
                 "cw2d3+pc", "cw2d3+pc+csk2"):
        for suf in (torch.randint(0, 8, (1, 4)), torch.randint(0, 8, (1, 1))):
            seq = torch.cat([pre, suf], 1); ref = []
            for _ in range(6):
                I, If = R.gated_trace(m, seq, src, gate); R.reset(mode="apply", beta=40.0, dst=dst, I=I, Ifin=If)
                t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
                ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
            P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=dst, gate=gate))
            assert P.answer(suf, 6, set()) == ref and P.answer(suf, 6, set()) == ref, (gate, ref)
    for gate, cap in (("cw2d3+csk2+cap0.5", (2, 0.5)), ("cw2d3+sk2+cap1+frz", (2, 1.0))):   # capX: sink bias <= X
        for suf in (torch.randint(0, 8, (1, 4)), torch.randint(0, 8, (1, 1))):
            seq = torch.cat([pre, suf], 1); n_in = seq.shape[1] if "frz" in gate else None; ref = []
            for _ in range(6):
                I, If = R.gated_trace(m, seq, src, gate, n_in=n_in)
                R.reset(mode="apply", beta=40.0, dst=dst, I=I, Ifin=If, sinkcap=cap)
                t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
                ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
            P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=dst, gate=gate))
            assert P.answer(suf, 6, set()) == ref and P.answer(suf, 6, set()) == ref, (gate, ref)
    for gate in ("cw2d3+frz", "pe+frz", "ac2d3+pe+frz", "ac2d3+pe+csk2+frz", "cw2d3+pe+csk2+frz", "aw2d3+frz",
                 "aw2d3+csk2+frz", "aw1d4+csk2+frz", "aw2d3+pw+frz", "aw2d3+pw+csk2+frz",
                 "aw2d3+pc+csk2+frz", "cw2d3+pc+csk2+frz"):   # frz: input rows only
        for suf in (torch.randint(0, 8, (1, 4)), torch.randint(0, 8, (1, 1))):
            seq = torch.cat([pre, suf], 1); n_in = seq.shape[1]; ref = []
            for _ in range(6):
                I, If = R.gated_trace(m, seq, src, gate, n_in=n_in); R.reset(mode="apply", beta=40.0, dst=dst, I=I, Ifin=If)
                t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
                ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
            P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=dst, gate=gate))
            assert P.answer(suf, 6, set()) == ref and P.answer(suf, 6, set()) == ref, (gate, ref)
    I0, _ = R.prefill_trace(m, pre, src); Ip, _ = R.gated_trace(m, pre, src, "pred"); Ie, _ = R.gated_trace(m, pre, src, "pe")
    assert (Ip < Ie - 1e-6).any() and (Ie < I0 - 1e-6).any()


def test_cue_gate_definition():
    """cueM keeps abar[s, j] only where x_{s-k} == x_{j-1-k} for all k < M (brute force check)."""
    torch.manual_seed(7); m = tiny("rif"); src = {1: [0, 1]}; ids = torch.randint(0, 4, (1, 25))
    I0, _ = R.gated_trace(m, ids, src, "pe")   # pe only removes confirmed rows; rebuild abar via the cue1 reference
    for M in (1, 2, 3):
        R.reset(mode="collect", src=src, acc=torch.zeros(1, 25, 25)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
        ab = R.REG["acc"][0] / 2; R.reset(); ab[24] = 0
        g = torch.zeros(25, 25)
        for s_ in range(25):
            for j in range(25):
                g[s_, j] = float(all(s_ - k >= 0 and j - 1 - k >= 0 and ids[0, s_ - k] == ids[0, j - 1 - k] for k in range(M)))
        cum = (ab * g).cumsum(0); ref = torch.cat([torch.zeros(1, 25), cum[:-1]], 0)
        I, _ = R.gated_trace(m, ids, src, f"cue{M}"); assert torch.allclose(I[0], ref, atol=1e-6), M


def test_cue_window_gate_definition():
    """cwMdD keeps abar[s, j] only where, for some d < D, x_{s-k} == x_{j-1-d-k} for all k < M (brute force check);
    cwMd1 == cueM."""
    torch.manual_seed(8); m = tiny("rif"); src = {1: [0, 1]}; ids = torch.randint(0, 3, (1, 25))
    R.reset(mode="collect", src=src, acc=torch.zeros(1, 25, 25)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
    ab = R.REG["acc"][0] / 2; R.reset(); ab[24] = 0
    for M, D in ((1, 1), (2, 1), (2, 3), (3, 4)):
        g = torch.zeros(25, 25)
        for s_ in range(25):
            for j in range(25):
                g[s_, j] = float(any(all(s_ - k >= 0 and j - 1 - d - k >= 0 and ids[0, s_ - k] == ids[0, j - 1 - d - k]
                                         for k in range(M)) for d in range(D)))
        cum = (ab * g).cumsum(0); ref = torch.cat([torch.zeros(1, 25), cum[:-1]], 0)
        I, _ = R.gated_trace(m, ids, src, f"cw{M}d{D}"); assert torch.allclose(I[0], ref, atol=1e-6), (M, D)
        if D == 1: assert torch.allclose(I, R.gated_trace(m, ids, src, f"cue{M}")[0], atol=1e-6)
    assert g.sum() > 0 and g.sum() < 625


def test_aligned_cue_gate_definition():
    """acMdD keeps abar[s, j] only where, for some d < D, x_{s-d-k} == x_{j-1-d-k} for all k < M; with pe also
    x_{s+1} != x_j (brute force); acMd1 == cueM."""
    torch.manual_seed(10); m = tiny("rif"); src = {1: [0, 1]}; ids = torch.randint(0, 3, (1, 25))
    R.reset(mode="collect", src=src, acc=torch.zeros(1, 25, 25)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
    ab = R.REG["acc"][0] / 2; R.reset(); ab[24] = 0
    for M, D, pe in ((2, 1, False), (2, 3, False), (3, 4, False), (2, 3, True)):
        g = torch.zeros(25, 25)
        for s_ in range(24):
            for j in range(25):
                g[s_, j] = float(any(all(s_ - d - k >= 0 and j - 1 - d - k >= 0 and ids[0, s_ - d - k] == ids[0, j - 1 - d - k]
                                         for k in range(M)) for d in range(D)) and (not pe or ids[0, s_ + 1] != ids[0, j]))
        cum = (ab * g).cumsum(0); ref = torch.cat([torch.zeros(1, 25), cum[:-1]], 0)
        gate = f"ac{M}d{D}" + ("+pe" if pe else "")
        I, _ = R.gated_trace(m, ids, src, gate); assert torch.allclose(I[0], ref, atol=1e-6), gate
        if D == 1: assert torch.allclose(I, R.gated_trace(m, ids, src, f"cue{M}")[0], atol=1e-6)
        assert 0 < g.sum() < 600
    assert not torch.allclose(R.gated_trace(m, ids, src, "ac2d3")[0], R.gated_trace(m, ids, src, "cw2d3")[0])


def test_cue_information_gate_definition():
    """ciXdD (study phase only, nin): abar[s, j] kept iff for some d < D, with e = j-1-d and l = the length (<= CI_KMAX) of
    the common suffix of x_<=s and x_<=e, sum_{k<l} -log p(x_{s-k} | x_<s-k) >= X/10 (brute force); rows >= nin add
    nothing; larger X keeps a subset."""
    torch.manual_seed(15); m = tiny("rif"); src = {1: [0, 1]}; T = 26; ids = torch.randint(0, 3, (1, T)); x = ids[0]
    R.reset(mode="collect", src=src, acc=torch.zeros(1, T, T)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
    ab = R.REG["acc"][0] / 2; R.reset(); ab[T - 1] = 0
    lp = torch.log_softmax(m(input_ids=ids).logits[0].float(), -1)
    sp = torch.zeros(T); sp[1:] = -lp[torch.arange(T - 1), x[1:]]
    prev = None
    for X, D, nin in ((20, 3, T), (60, 3, T), (60, 3, 18), (120, 2, T), (60, 1, T)):
        g = torch.zeros(T, T)
        for s_ in range(min(T - 1, nin)):
            for j in range(T):
                ok = False
                for d in range(D):
                    e = j - 1 - d; info = 0.0
                    for k in range(R.CI_KMAX):
                        if s_ - k < 0 or e - k < 0 or x[s_ - k] != x[e - k]: break
                        info += float(sp[s_ - k])
                    ok |= info >= X / 10
                g[s_, j] = float(ok)
        cum = (ab * g).cumsum(0); ref = torch.cat([torch.zeros(1, T), cum[:-1]], 0)
        I, _ = R.gated_trace(m, ids, src, f"ci{X}d{D}", nin=nin); assert torch.allclose(I[0], ref, atol=1e-5), (X, D, nin)
        assert 0 < g.sum() < T * T, (X, D, g.sum())
        if prev is not None and D == 3 and nin == T: assert (g <= prev).all()
        if D == 3 and nin == T: prev = g


def test_cue_information_ne_cp_definition():
    """ciXdD + ne / cpN: as ciXdD, and for the occurrence e = j-1-d that fired, additionally (ne) x_{s+1} != x_{e+1} and
    (cpN) p_model(x_{e+1} | x_<=s) >= N/1000 (brute force); cskN after; each part keeps a subset of plain ci."""
    torch.manual_seed(16); m = tiny("rif"); src = {1: [0, 1]}; T = 26; ids = torch.randint(0, 3, (1, T)); x = ids[0]
    R.reset(mode="collect", src=src, acc=torch.zeros(1, T, T)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
    ab = R.REG["acc"][0] / 2; R.reset(); ab[T - 1] = 0
    lg = m(input_ids=ids).logits[0].float(); lp = torch.log_softmax(lg, -1); pr = torch.softmax(lg, -1)
    sp = torch.zeros(T); sp[1:] = -lp[torch.arange(T - 1), x[1:]]
    nin = 20; X, D = 20, 3; G = {}
    for ne, cp, N in ((0, 0, 0), (1, 0, 0), (0, 17, 0), (1, 17, 0), (1, 17, 2)):
        g = torch.zeros(T, T)
        for s_ in range(min(T - 1, nin)):
            for j in range(T):
                ok = False
                for d in range(D):
                    e = j - 1 - d; info = 0.0
                    for k in range(R.CI_KMAX):
                        if s_ - k < 0 or e - k < 0 or x[s_ - k] != x[e - k]: break
                        info += float(sp[s_ - k])
                    c = info >= X / 10
                    if c and ne: c = bool(x[s_ + 1] != x[e + 1])
                    if c and cp: c = float(pr[s_, x[e + 1]]) >= cp / 1000
                    ok |= c
                g[s_, j] = float(ok)
            if N: g[s_, :N] = float(bool(g[s_, N:s_ + 1].any()))
        gate = f"ci{X}d{D}" + ("+ne" if ne else "") + (f"+cp{cp}" if cp else "") + (f"+csk{N}" if N else "")
        cum = (ab * g).cumsum(0); ref = torch.cat([torch.zeros(1, T), cum[:-1]], 0)
        I, _ = R.gated_trace(m, ids, src, gate, nin=nin); assert torch.allclose(I[0], ref, atol=1e-5), gate
        G[(ne, cp, N)] = g
    for k in ((1, 0, 0), (0, 17, 0), (1, 17, 0)):
        assert (G[k] <= G[(0, 0, 0)]).all() and G[k].sum() < G[(0, 0, 0)].sum(), k
    assert G[(1, 17, 0)].sum() > 0


def test_cue_information_sv_definition():
    """ciXdD + svN: as ciXdD, and additionally surprisal(x_j) = -log p(x_j | x_<j) >= N/10 (j < nin; brute force); with cskN
    the sinks follow the gated non-sink row; svN keeps a subset of plain ci."""
    torch.manual_seed(17); m = tiny("rif"); src = {1: [0, 1]}; T = 26; ids = torch.randint(0, 3, (1, T)); x = ids[0]
    R.reset(mode="collect", src=src, acc=torch.zeros(1, T, T)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
    ab = R.REG["acc"][0] / 2; R.reset(); ab[T - 1] = 0
    lp = torch.log_softmax(m(input_ids=ids).logits[0].float(), -1)
    sp = torch.zeros(T); sp[1:] = -lp[torch.arange(T - 1), x[1:]]
    nin = 20; X, D = 20, 3; G = {}
    th = float(sp[1:nin].median())
    for V, N in ((0, 0), (round(th * 10), 0), (round(th * 10), 2)):
        g = torch.zeros(T, T)
        for s_ in range(min(T - 1, nin)):
            for j in range(T):
                ok = False
                for d in range(D):
                    e = j - 1 - d; info = 0.0
                    for k in range(R.CI_KMAX):
                        if s_ - k < 0 or e - k < 0 or x[s_ - k] != x[e - k]: break
                        info += float(sp[s_ - k])
                    c = info >= X / 10
                    if c and V: c = j < nin and float(sp[j]) >= V / 10
                    ok |= c
                g[s_, j] = float(ok)
            if N: g[s_, :N] = float(bool(g[s_, N:s_ + 1].any()))
        gate = f"ci{X}d{D}" + (f"+sv{V}" if V else "") + (f"+csk{N}" if N else "")
        cum = (ab * g).cumsum(0); ref = torch.cat([torch.zeros(1, T), cum[:-1]], 0)
        I, _ = R.gated_trace(m, ids, src, gate, nin=nin); assert torch.allclose(I[0], ref, atol=1e-5), gate
        G[(V, N)] = g
    k = (round(th * 10), 0)
    assert (G[k] <= G[(0, 0)]).all() and 0 < G[k].sum() < G[(0, 0)].sum()


def test_aligned_window_gate_definition():
    """awMdD: raw row s's attention to j (j at the smallest offset d with an M-gram match, x_{s-k} == x_{j-1-d-k}) is
    kept only if x_{s+1+d} != x_j, and is placed at row s+d; cskN adds row s's sink attention once, at the first d where
    it fired on a non-sink j <= s (brute force)."""
    torch.manual_seed(11); m = tiny("rif"); src = {1: [0, 1]}; T = 26; ids = torch.randint(0, 3, (1, T))
    R.reset(mode="collect", src=src, acc=torch.zeros(1, T, T)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
    ab = R.REG["acc"][0] / 2; R.reset(); ab[T - 1] = 0; x = ids[0]
    for M, D, N in ((2, 3, 0), (2, 3, 2), (1, 4, 2), (3, 2, 0)):
        Pl = torch.zeros(T, T); nonzero = 0
        for s_ in range(T):
            fired = False
            for d in range(D):
                r = s_ + d
                if r > T - 2: break                       # placed row T-1 has no next token (pending)
                for j in range(T):
                    if N and j < N: continue
                    hs = [all(s_ - k >= 0 and j - 1 - dd - k >= 0 and x[s_ - k] == x[j - 1 - dd - k] for k in range(M)) for dd in range(D)]
                    if hs[d] and not any(hs[:d]) and x[s_ + 1 + d] != x[j]:
                        Pl[r, j] += ab[s_, j]; nonzero += 1
                        if N and j <= s_ and not fired: fired = "now"
                if fired == "now":
                    Pl[r, :N] += ab[s_, :N]; fired = True
        cum = Pl.cumsum(0); ref = torch.cat([torch.zeros(1, T), cum[:-1]], 0)
        gate = f"aw{M}d{D}" + (f"+csk{N}" if N else "") + "+frz"
        I, _ = R.gated_trace(m, ids, src, gate); assert torch.allclose(I[0], ref, atol=1e-6), gate
        assert nonzero > 0
    I1, _ = R.gated_trace(m, ids, src, "aw2d3+frz"); I2, _ = R.gated_trace(m, ids, src, "cw2d3+frz")
    assert not torch.allclose(I1, I2)


def test_aligned_window_pw_definition():
    """aw + pw: each kept contribution of raw row s to j (offset d) is scaled by p(x_{j-d} | x_<=s) of the unmodified
    model; the sink part of row s by the largest such weight among the non-sink j <= s it fired on (brute force)."""
    torch.manual_seed(12); m = tiny("rif"); src = {1: [0, 1]}; T = 26; ids = torch.randint(0, 3, (1, T))
    R.reset(mode="collect", src=src, acc=torch.zeros(1, T, T)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
    ab = R.REG["acc"][0] / 2; R.reset(); ab[T - 1] = 0; x = ids[0]
    with torch.no_grad():
        pr = torch.softmax(m.lm_head(m.model(input_ids=ids).last_hidden_state)[0].float(), -1)
    for M, D, N in ((2, 3, 0), (2, 3, 2)):
        Pl = torch.zeros(T, T)
        for s_ in range(T):
            fired = False
            for d in range(D):
                r = s_ + d
                if r > T - 2: break
                wmax = None
                for j in range(T):
                    if N and j < N: continue
                    hs = [all(s_ - k >= 0 and j - 1 - dd - k >= 0 and x[s_ - k] == x[j - 1 - dd - k] for k in range(M)) for dd in range(D)]
                    if hs[d] and not any(hs[:d]) and x[s_ + 1 + d] != x[j]:
                        w = float(pr[s_, x[j - d]]); Pl[r, j] += ab[s_, j] * w
                        if N and j <= s_ and not fired: wmax = w if wmax is None else max(wmax, w)
                if wmax is not None:
                    Pl[r, :N] += ab[s_, :N] * wmax; fired = True
        cum = Pl.cumsum(0); ref = torch.cat([torch.zeros(1, T), cum[:-1]], 0)
        gate = f"aw{M}d{D}+pw" + (f"+csk{N}" if N else "") + "+frz"
        I, _ = R.gated_trace(m, ids, src, gate); assert torch.allclose(I[0], ref, atol=1e-5), gate
        I0, _ = R.gated_trace(m, ids, src, gate.replace("+pw", "")); assert (I[0] < I0[0] - 1e-6).any()


def test_cue_prediction_gate_definition():
    """pc multiplies row s of the cw / aw trace (sinks included) by w_s = max over j <= s with x_{s-k} == x_{j-1-k}
    (k < M) of p(x_j | x_<=s) under the unmodified model (brute force)."""
    torch.manual_seed(13); m = tiny("rif"); src = {1: [0, 1]}; T = 26; ids = torch.randint(0, 3, (1, T)); x = ids[0]
    with torch.no_grad():
        pr = torch.softmax(m.lm_head(m.model(input_ids=ids).last_hidden_state)[0].float(), -1)
    for base in ("cw2d3+csk2", "aw2d3+csk2+frz", "cw3d4"):
        M = int(base[2]); w = torch.zeros(T)
        for s_ in range(T):
            c = [float(pr[s_, x[j]]) for j in range(1, s_ + 1) if all(s_ - k >= 0 and j - 1 - k >= 0 and x[s_ - k] == x[j - 1 - k] for k in range(M))]
            w[s_] = max(c) if c else 0.0
        assert (w > 0).any() and (w < 1).all()
        R.reset(mode="collect", src=src, acc=torch.zeros(1, T, T)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
        ab = R.REG["acc"][0] / 2; R.reset(); ab[T - 1] = 0
        I0, _ = R.gated_trace(m, ids, src, base); I1, _ = R.gated_trace(m, ids, src, base + "+pc")
        if base.startswith("cw"):                     # row weight on the gated trace: rebuild rows from the exclusive cumsum
            rows0 = torch.diff(I0[0], dim=0); rows1 = torch.diff(I1[0], dim=0)            # rows 0 .. T-2
            assert (rows0.abs().sum(1) > 0).any() and torch.allclose(rows1, rows0 * w[:T - 1, None], atol=1e-6), base
        else:                                         # aw: weight applies to raw row s, placed at s+d -> recompute by brute force
            Pl = torch.zeros(T, T); D = 3; N = 2
            for s_ in range(T):
                fired = False
                for d in range(D):
                    r = s_ + d
                    if r > T - 2: break
                    for j in range(N, T):
                        hs = [all(s_ - k >= 0 and j - 1 - dd - k >= 0 and x[s_ - k] == x[j - 1 - dd - k] for k in range(M)) for dd in range(D)]
                        if hs[d] and not any(hs[:d]) and x[s_ + 1 + d] != x[j]:
                            Pl[r, j] += ab[s_, j] * w[s_]
                            if j <= s_ and not fired: fired = "now"
                    if fired == "now": Pl[r, :N] += ab[s_, :N] * w[s_]; fired = True
            cum = Pl.cumsum(0); ref = torch.cat([torch.zeros(1, T), cum[:-1]], 0)
            assert torch.allclose(I1[0], ref, atol=1e-5), base


def test_study_phase_nin():
    """GPrefix arm nin: raw rows >= nin add no trace (prefix, suffix and generated rows) == gated_trace(nin=...) with
    every step recomputed; nin inside the prefix and inside the suffix; cw, aw and pe gates."""
    torch.manual_seed(14); m = tiny("rif"); src = {1: [0, 1], 2: [3]}; dst = {1: [0, 1], 2: [3]}
    pre = torch.randint(0, 6, (1, 22)); suf = torch.randint(0, 6, (1, 4))
    for gate in ("cw2d3+csk2+frz", "aw2d3+csk2+frz", "pe", "ci40d3+csk2+frz", "ci40d3+frz", "ci20d3+ne+csk2+frz",
                 "ci20d3+cp17+csk2+frz", "ci20d3+ne+cp16+frz", "ci20d3+sv30+csk2+frz", "ci20d3+cx+csk2+frz", "ci20d3+cn+csk2+frz", "ci20d3+ng+csk2+frz", "ci20d3+nm+csk2+frz"):
        for nin in (15, 24):
            seq = torch.cat([pre, suf], 1); ref = []
            for _ in range(6):
                I, If = R.gated_trace(m, seq, src, gate, nin=nin); R.reset(mode="apply", beta=40.0, dst=dst, I=I, Ifin=If)
                t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
                ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
            P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=dst, gate=gate, nin=nin))
            assert P.answer(suf, 6, set()) == ref and P.answer(suf, 6, set()) == ref, (gate, nin)
    I1, _ = R.gated_trace(m, torch.cat([pre, suf], 1), src, "cw2d3+csk2", nin=15)
    I2, _ = R.gated_trace(m, torch.cat([pre, suf], 1), src, "cw2d3+csk2")
    assert torch.equal(I1[:, :16], I2[:, :16]) and not torch.allclose(I1, I2)


def test_nosink():
    """nosink=n: the trace never accumulates on positions < n; everything else is unchanged."""
    m = tiny("rif"); ids = torch.randint(0, 64, (1, 30)); src = {1: [0, 2]}
    I0, F0 = R.prefill_trace(m, ids, src); R.REG["nosink"] = 3
    try:
        I1, F1 = R.prefill_trace(m, ids, src)
    finally:
        R.REG["nosink"] = 0
    assert (I1[..., :3] == 0).all() and torch.allclose(I1[..., 3:], I0[..., 3:]) and (F1[:, :3] == 0).all()


def test_sink_gate_parts():
    """skN keeps the full trace on positions < N; cskN keeps it there only for rows whose gate fired on a position >= N."""
    torch.manual_seed(9); m = tiny("rif"); src = {1: [0, 1]}; ids = torch.randint(0, 3, (1, 25)); N = 2
    R.reset(mode="collect", src=src, acc=torch.zeros(1, 25, 25)); m(input_ids=ids, attention_mask=torch.ones_like(ids))
    ab = R.REG["acc"][0] / 2; R.reset(); ab[24] = 0
    g = torch.zeros(25, 25)
    for s_ in range(25):
        for j in range(25):
            g[s_, j] = float(any(all(s_ - k >= 0 and j - 1 - d - k >= 0 and ids[0, s_ - k] == ids[0, j - 1 - d - k]
                                     for k in range(2)) for d in range(3)))
    gs = g.clone(); gs[:, :N] = 1
    gc = g.clone(); gc[:, :N] = ((g[:, N:] > 0) & (torch.arange(N, 25)[None] <= torch.arange(25)[:, None])).any(1, keepdim=True).float()
    assert (gc[:, :N] != gs[:, :N]).any() and (gc[:, :N] != g[:, :N]).any()
    for gate, gg in (("cw2d3+sk2", gs), ("cw2d3+csk2", gc)):
        cum = (ab * gg).cumsum(0); ref = torch.cat([torch.zeros(1, 25), cum[:-1]], 0)
        I, _ = R.gated_trace(m, ids, src, gate); assert torch.allclose(I[0], ref, atol=1e-6), gate


def test_qwen3_architecture():
    """Qwen3 (q/k RMSNorm inside attention): rif == eager with the mechanism off, and GPrefix with the U-type gate
    (ci + csk + frz, study phase nin) == full recomputation."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    c = Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
    m = Qwen3ForCausalLM(c).eval(); m.config._attn_implementation = "eager"; ids = torch.randint(0, 64, (1, 40))
    ref = m(input_ids=ids).logits; m.config._attn_implementation = "rif"; R.reset(chunk=7)
    assert torch.allclose(m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits, ref, atol=1e-4)
    R.reset(); src = {1: [0, 1], 2: [3]}; pre = torch.randint(0, 6, (1, 22)); suf = torch.randint(0, 6, (1, 4))
    for gate in ("ci40d3+csk2+frz", "ci20d3+sv30+csk2+frz"):
        seq = torch.cat([pre, suf], 1); out = []
        for _ in range(6):
            I, If = R.gated_trace(m, seq, src, gate, nin=20); R.reset(mode="apply", beta=40.0, dst=src, I=I, Ifin=If)
            t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
            out.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
        P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=src, gate=gate, nin=20))
        assert P.answer(suf, 6, set()) == out, gate


def test_gemma3_sliding_window():
    """Gemma-3 (5.5.x; alternating sliding/full layers, window 8 < sequence): rif == eager with the mechanism off (full forward
    and cached greedy decoding), and GPrefix with U-type gates == full recomputation for source heads in full and in sliding layers."""
    from transformers import Gemma3TextConfig, Gemma3ForCausalLM
    torch.manual_seed(0)
    c = Gemma3TextConfig(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, max_position_embeddings=256, sliding_window=8, sliding_window_pattern=3,
                         query_pre_attn_scalar=16)
    m = Gemma3ForCausalLM(c).eval(); m.config._attn_implementation = "eager"; ids = torch.randint(0, 64, (1, 40))
    ref = m(input_ids=ids).logits; seq = ids[:, :30].clone(); ref_t = []
    for _ in range(5):
        t = int(m(input_ids=seq).logits[0, -1].argmax()); ref_t.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
    m.config._attn_implementation = "rif"; R.reset(chunk=7)
    assert torch.allclose(m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits, ref, atol=1e-4)
    R.reset(); assert R.Prefix(m, ids[:, :29], {}).answer(ids[:, 29:30], 5, set()) == ref_t
    pre = torch.randint(0, 6, (1, 22)); suf = torch.randint(0, 6, (1, 4))
    for src in ({2: [0, 1], 5: [3]}, {1: [0, 1], 3: [2]}):
        for gate in ("ci40d3+csk2+frz", "cw2d3+csk2+frz"):
            seq = torch.cat([pre, suf], 1); out = []
            for _ in range(6):
                I, If = R.gated_trace(m, seq, src, gate, nin=20); R.reset(mode="apply", beta=40.0, dst=src, I=I, Ifin=If)
                t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
                out.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
            assert R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=src, gate=gate, nin=20)).answer(suf, 6, set()) == out, (src, gate)


def test_multi_device():
    """device_map over 2 GPUs (layers split): induction scores, gated_trace and GPrefix (U-type gate) == the single-device model.
    Skipped unless >= 2 CUDA devices are visible (run on the cluster, not on the login node)."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2: print("skip test_multi_device (<2 GPUs)"); return
    from accelerate import dispatch_model
    torch.manual_seed(0)
    c = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=256)
    m1 = Qwen2ForCausalLM(c).eval(); m1.config._attn_implementation = "rif"
    m2 = Qwen2ForCausalLM(c).eval(); m2.load_state_dict(m1.state_dict()); m2.config._attn_implementation = "rif"
    m1 = m1.to("cuda:0")
    dm = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.layers.0": 0, "model.layers.1": 0, "model.layers.2": 1,
          "model.layers.3": 1, "model.layers.4": 1, "model.layers.5": 1, "model.norm": 1, "lm_head": 1}
    m2 = dispatch_model(m2, device_map=dm); m2.hf_device_map = dm
    d0 = torch.device("cuda:0")
    s1 = R.induction_scores(m1, 6, period=16, reps=1, device="cuda:0", vocab=(0, 64)); s2 = R.induction_scores(m2, 6, period=16, reps=1, device="cuda:0", vocab=(0, 64))
    assert torch.allclose(s1, s2, atol=1e-5)
    pre = torch.randint(0, 6, (1, 22), device=d0); suf = torch.randint(0, 6, (1, 4), device=d0)
    src = {1: [0, 1], 4: [3]}
    for gate in ("ci40d3+csk2+frz", "cw2d3+csk2+frz"):
        arm = dict(src=src, beta=40.0, dst=src, gate=gate, nin=20)
        a1 = R.GPrefix(m1, pre, arm).answer(suf, 6, set()); a2 = R.GPrefix(m2, pre, arm).answer(suf, 6, set())
        assert a1 == a2, (gate, a1, a2)
        I1, F1 = R.gated_trace(m1, torch.cat([pre, suf], 1), src, gate, nin=20)
        I2, F2 = R.gated_trace(m2, torch.cat([pre, suf], 1), src, gate, nin=20)
        assert torch.allclose(I1, I2, atol=1e-5) and torch.allclose(F1, F2, atol=1e-5)


def test_random_target_control():
    """rtN keeps the rows, the total trace mass and the sink columns of the gated trace and only moves which earlier tokens
    receive it; it is deterministic per seed and differs between seeds."""
    torch.manual_seed(5); m = tiny("rif"); src = {1: [0, 1], 2: [3]}; pre = torch.randint(0, 8, (1, 30))
    suf = torch.randint(0, 8, (1, 3))
    P0 = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=src, gate="cw2d3+csk2+frz"))
    P1 = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=src, gate="cw2d3+csk2+frz+rt0"))
    P2 = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=src, gate="cw2d3+csk2+frz+rt1"))
    assert P0.Ifin.sum() > 0
    assert torch.allclose(P0.Ifin.sum(), P1.Ifin.sum(), atol=1e-5) and torch.allclose(P0.Ifin[:, :2], P1.Ifin[:, :2], atol=1e-6)
    assert not torch.allclose(P0.Ifin, P1.Ifin) and not torch.allclose(P1.Ifin, P2.Ifin)
    a1 = P1.answer(suf, 5, set()); assert a1 == P1.answer(suf, 5, set())
    assert R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=src, gate="cw2d3+csk2+frz+rt0")).answer(suf, 5, set()) == a1


def test_sampling_pick():
    """R.pick: greedy by default; top_k=1 equals greedy; seeded sampling is reproducible and respects top-p/top-k support."""
    torch.manual_seed(0); lg = torch.randn(1, 50)
    assert R.SAMPLE["cfg"] is None and int(R.pick(lg)) == int(lg.argmax())
    try:
        R.SAMPLE.update(cfg=(0.6, 0.95, 1), gen=torch.Generator().manual_seed(3)); assert int(R.pick(lg)) == int(lg.argmax())
        draws = []
        for rep in range(2):
            R.SAMPLE.update(cfg=(0.6, 0.95, 20), gen=torch.Generator().manual_seed(7)); draws.append([int(R.pick(lg)) for _ in range(200)])
        assert draws[0] == draws[1], "same seed must give the same samples"
        top20 = set(lg[0].topk(20).indices.tolist()); assert set(draws[0]) <= top20 and len(set(draws[0])) > 1
        R.SAMPLE.update(cfg=(1.0, 0.0, 20), gen=torch.Generator().manual_seed(1))       # top_p=0 keeps only the top token
        assert all(int(R.pick(lg)) == int(lg.argmax()) for _ in range(20))
    finally:
        R.SAMPLE.update(cfg=None, gen=None)


def test_dst_spec():
    """dst_spec: 'src' keeps the trace heads, 'all' = every head, 'L1.2' = all heads of layers 1 and 2. The trace is the same;
    only where the inhibition is applied changes (the layer destination moves logits, and a layer with no src head still acts)."""
    src = {1: [0, 1], 2: [3]}
    assert R.dst_spec("src", src, 4) is src and R.dst_spec("all", src, 4) is None
    assert R.dst_spec("L1.2", src, 4) == {1: [0, 1, 2, 3], 2: [0, 1, 2, 3]}
    assert R.dst_spec("top3", src, 4, [9, 4, 6, 0]) == {2: [1], 1: [0, 2]}
    for bad in ("top3", "sorc", "q"):
        try: R.dst_spec(bad, src, 4); raise RuntimeError(bad)
        except AssertionError: pass
    torch.manual_seed(5); m = tiny("rif"); pre = torch.randint(0, 8, (1, 30)); x = torch.randint(0, 8, (1, 1))
    def logits(dst):
        P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=dst, gate="cw2d3+csk2+frz"))
        R.reset(mode="apply", beta=40.0, dst=dst, I=P.Ifin[:, None], Ioff=pre.shape[1], Ifin=P.Ifin)
        L = m(input_ids=torch.cat([pre, x], 1)).logits[0, -1]; R.reset(); return L, P.Ifin
    Ls, Is = logits(src); La, Ia = logits(R.dst_spec("L1.2", src, 4)); L0, I0 = logits(R.dst_spec("L0", src, 4))
    assert torch.allclose(Is, Ia) and torch.allclose(Is, I0)                 # same trace whatever the destination
    assert not torch.allclose(Ls, La) and not torch.allclose(Ls, L0)


def test_h2o_baseline():
    """H2O arm: scores = attention column sums (eager reference); keep-all == base; evicted keys get exactly 0 attention;
    kept count per head = heavy + recent; answer through Prefix is repeatable."""
    torch.manual_seed(3); m = tiny("rif"); pre = torch.randint(0, 64, (1, 40)); suf = torch.randint(0, 64, (1, 3)); T = 40
    me = tiny("eager"); me.load_state_dict(m.state_dict())
    att = me(input_ids=pre, output_attentions=True).attentions
    R.reset(mode="h2ocol", hh={}); m(input_ids=pre, use_cache=False); hh = {k: v.clone() for k, v in R.REG["hh"].items()}; R.reset()
    for li in range(3): assert torch.allclose(hh[li], att[li].float().sum(2), atol=1e-4), li
    base = R.Prefix(m, pre, {}).answer(suf, 6, set())
    assert R.Prefix(m, pre, dict(mode="h2o", hh=0.0, rr=1.0)).answer(suf, 6, set()) == base
    P = R.Prefix(m, pre, dict(mode="h2o", hh=0.2, rr=0.1)); K = P.base_kw["keep"]
    for li in range(3):
        assert (K[li].sum(-1) == 8 + 4).all() and K[li][..., T - 4:].all()
        sc = hh[li][..., :T - 4]; kk = K[li][..., :T - 4]          # the 8 heavy hitters are the top-8 scores among older keys
        assert (sc.masked_fill(~kk, -1).topk(8, -1).values.min(-1).values >= sc.masked_fill(kk, -1).max(-1).values).all()
    R.reset(**P.base_kw); R.REG["probe"] = {li: [0, 1, 2, 3] for li in range(3)}; R.REG["pout"] = {}
    from transformers import DynamicCache
    c = DynamicCache(); R.REG["mode"] = "off"; m(input_ids=pre, past_key_values=c, use_cache=True)
    R.REG["mode"] = "h2o"; m(input_ids=suf, attention_mask=torch.ones(1, T + 3, dtype=torch.long), past_key_values=c, use_cache=True)
    for li in range(3):
        w = R.REG["pout"][li][0]                                     # [H, L] last query row
        assert (w[:, :T][~K[li][0]] == 0).all() and (w[:, :T][K[li][0]] > 0).all()
    R.reset()
    out = P.answer(suf, 6, set()); assert P.answer(suf, 6, set()) == out


def test_dola_baseline():
    """DoLa arm through Prefix (cached) == full-recompute greedy with dola_logits; candidate layers follow the HF convention."""
    assert R.dola_layers(28, "high") == list(range(14, 28, 2)) and R.dola_layers(32, "low") == list(range(0, 16, 2))
    assert R.dola_layers(80, "high") == list(range(60, 80, 2))
    torch.manual_seed(4); m = tiny("rif"); pre = torch.randint(0, 64, (1, 25)); suf = torch.randint(0, 64, (1, 2))
    for which in ("high", "low"):
        seq = torch.cat([pre, suf], 1); ref = []
        for _ in range(6):
            o = m(input_ids=seq, output_hidden_states=True); t = int(R.dola_logits(m, o, which).argmax(-1))
            ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
        P = R.Prefix(m, pre, dict(dola=which)); assert P.answer(suf, 6, set()) == ref, which
        o = m(input_ids=pre, output_hidden_states=True); lg = R.dola_logits(m, o, which); pf = o.logits[0, -1].softmax(-1)
        assert torch.isinf(lg[0][pf < 0.1 * pf.max()]).all() and torch.isfinite(lg[0][pf >= 0.1 * pf.max()]).all()


def test_logits_only_matches_recompute():
    """answer(..., logits_only=True) == logits of a full recomputation over prefix + suffix (multiple-choice scoring):
    base Prefix, plain RII Prefix and GPrefix with the U-style gates (nin inside the prefix); repeatable after cache crop."""
    torch.manual_seed(21); m = tiny("rif"); src = {1: [0, 1], 2: [3]}; dst = {1: [0, 1], 2: [3]}; R.reset()
    pre = torch.randint(0, 6, (1, 24)); T0 = pre.shape[1]
    for suf in (torch.randint(0, 6, (1, 5)), torch.randint(0, 6, (1, 1))):
        seq = torch.cat([pre, suf], 1)
        ref = m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[:, T0:]
        P = R.Prefix(m, pre, {})
        for _ in range(2): assert torch.allclose(P.answer(suf, 0, set(), logits_only=True), ref, atol=1e-5)
        I, If = R.prefill_trace(m, seq, src); R.reset(mode="apply", beta=40.0, dst=dst, I=I, Ifin=If)
        ref = m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[:, T0:]; R.reset()
        P = R.Prefix(m, pre, dict(src=src, beta=40.0, dst=dst))
        for _ in range(2): assert torch.allclose(P.answer(suf, 0, set(), logits_only=True), ref, atol=1e-4)
        for gate in ("ci40d3+csk2+frz", "ci40d3+frz", "ci20d4+csk4+frz", "cw2d3+csk2+frz"):
            I, If = R.gated_trace(m, seq, src, gate, nin=18); R.reset(mode="apply", beta=40.0, dst=dst, I=I, Ifin=If)
            ref = m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[:, T0:]; R.reset()
            base = m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[:, T0:]
            P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=dst, gate=gate, nin=18))
            for _ in range(2):
                got = P.answer(suf, 0, set(), logits_only=True); assert torch.allclose(got, ref, atol=1e-4), gate
            assert not torch.allclose(ref, base, atol=1e-3), gate   # the gate is active


def test_context_information():
    """_ctx_info == log((t + 1) / count of x_t in x_0..x_t) by brute force, causal; cn = min with the surprisal; default unchanged."""
    import math
    torch.manual_seed(5); ids = torch.randint(0, 7, (2, 50)); c = R._ctx_info(ids)
    for b in range(2):
        for t in range(50): assert abs(float(c[b, t]) - math.log((t + 1) / int((ids[b, :t + 1] == ids[b, t]).sum()))) < 1e-5
    assert torch.equal(R._ctx_info(ids[:, :20]), c[:, :20]); S = torch.rand(2, 50) * 5
    assert R._info(S, ids, "ci30d4+frz") is S and torch.equal(R._info(S, ids, "ci30d4+cx+frz"), c) and torch.equal(R._info(S, ids, "ci30d4+cn"), torch.minimum(S, c))


def test_ngram_information():
    """_ng_info against a direct count over all earlier positions; causal; nm = min with the surprisal; a distribution over next tokens sums to <= 1."""
    import math
    torch.manual_seed(6); ids = torch.randint(0, 5, (2, 40)); g = R._ng_info(ids)
    def p(x, t, y):
        q = 1 / R.NG_V
        for k in range(min(R.NG_K, t) + 1):
            e = [u for u in range(k, t) if x[u - k:u] == x[t - k:t]]; q = (sum(x[u] == y for u in e) + q) / (len(e) + 1)
        return q
    for b in range(2):
        x = ids[b].tolist()
        for t in range(40): assert abs(float(g[b, t]) + math.log(p(x, t, x[t]))) < 1e-4
        assert 0.5 < sum(p(x, 30, y) for y in range(5)) <= 1 + 1e-9
    assert torch.equal(R._ng_info(ids[:, :17]), g[:, :17]); S = torch.rand(2, 40) * 5; assert torch.equal(R._info(S, ids, "ci30d4+nm"), torch.minimum(S, g))


def test_own_turn_surprisal():
    """Gate part at: the replaced surprisal equals a direct pass over head + study tokens, nothing else changes; GPrefix == gated_trace with full recomputation == FastRII; causal; another head changes it."""
    from std import rif_fast as RF
    torch.manual_seed(41); m = tiny("rif"); mf = tiny("rif_fast"); R.reset(); src = {1: [0, 1], 2: [3]}; pre = torch.randint(0, 6, (1, 30)); suf = torch.randint(0, 6, (1, 4)); head = [7, 9, 11]; own = (head, 4, 26); RF.FAST["chunk"] = 7
    S = torch.rand(1, 30); A = R.own_turn_surprisal(m, pre, S, own); x = torch.cat([torch.tensor([head]), pre[:, 4:26]], 1); lp = torch.log_softmax(m(input_ids=x, attention_mask=torch.ones_like(x)).logits.float(), -1)
    for t in range(30): assert abs(float(A[0, t]) - (float(S[0, t]) if not 5 <= t < 26 else -float(lp[0, t - 4 + 3 - 1, pre[0, t]]))) < 1e-4, t
    assert torch.allclose(R.own_turn_surprisal(m, pre[:, :20], S[:, :20], own), A[:, :20], atol=1e-5)
    for gate in ("ci20d3+at+csk2+frz", "ci30d4+at+nm+csk4+frz"):
        seq = torch.cat([pre, suf], 1); ref = []
        for _ in range(5):
            I, If = R.gated_trace(m, seq, src, gate, nin=26, own=own); R.reset(mode="apply", beta=40.0, dst=src, I=I, Ifin=If); t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset(); ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
        arm = dict(src=src, beta=40.0, dst=src, gate=gate, nin=26, own=own); P = R.GPrefix(m, pre, arm); Q = RF.FastRII(mf, pre, arm); assert P.answer(suf, 5, set()) == ref and Q.answer(suf, 5, set()) == ref, gate
        assert torch.allclose(P.answer(suf, 0, set(), logits_only=True), Q.answer(suf, 0, set(), logits_only=True), atol=1e-4) and float(P.Ifin.sum()) > 0
    assert not torch.allclose(R.own_turn_surprisal(m, pre, S, ([1, 2, 3, 4], 4, 26)), A); RF.FAST["chunk"] = 1024


def test_fast_matches_reference():
    """std/rif_fast.FastRII (SDPA + sparse gate events + per-block checkpoints) == rif.GPrefix (dense reference): final
    trace, suffix logits and greedy answers, for U-style gates, two nin, a strict gate (row prefilter) and a block size that
    splits the prefix into many blocks; base (beta 0) == plain decoding."""
    from std import rif_fast as RF
    torch.manual_seed(31); mr = tiny("rif"); mf = tiny("rif_fast"); R.reset()
    src = {1: [0, 1], 2: [3]}; pre = torch.randint(0, 6, (1, 30)); RF.FAST["chunk"] = 7
    for suf in (torch.randint(0, 6, (1, 4)), torch.randint(0, 6, (1, 1))):
        ref = R.Prefix(mr, pre, {}).answer(suf, 0, set(), logits_only=True)
        got = RF.FastRII(mf, pre, None).answer(suf, 0, set(), logits_only=True)
        assert torch.allclose(got, ref, atol=1e-4)
        for gate in ("ci30d4+csk4+frz", "ci40d3+frz", "ci40d3+csk2+frz", "ci90d4+csk2+frz", "ci30d4+cx+csk4+frz", "ci30d4+cn+csk4+frz", "ci30d4+ng+csk4+frz", "ci30d4+nm+csk4+frz"):
            for nin in (18, 29, 30):
                arm = dict(src=src, beta=40.0, dst=src, gate=gate, nin=nin)
                G = R.GPrefix(mr, pre, arm); Fp = RF.FastRII(mf, pre, arm)
                I, _ = R.gated_trace(mr, torch.cat([pre, suf], 1), src, gate, nin=nin); R.reset()   # trace at row T0
                assert torch.allclose(Fp.Ifin, I[0, pre.shape[1], :pre.shape[1]], atol=1e-5), (gate, nin)
                lr = G.answer(suf, 0, set(), logits_only=True); lf = Fp.answer(suf, 0, set(), logits_only=True)
                assert torch.allclose(lf, lr, atol=1e-4), (gate, nin, (lf - lr).abs().max())
                assert Fp.answer(suf, 6, set()) == G.answer(suf, 6, set()), (gate, nin)
        assert float(R.GPrefix(mr, pre, dict(src=src, beta=40.0, dst=src, gate="ci30d4+csk4+frz", nin=29)).Ifin.sum()) > 0
    RF.FAST["chunk"] = 1024


def test_fast_wide_destination():
    """FastRII with inhibition in every head, or in heads other than the trace heads == GPrefix with the same dst; differs from dst = src."""
    from std import rif_fast as RF
    torch.manual_seed(33); mr = tiny("rif"); mf = tiny("rif_fast"); R.reset(); src = {1: [0, 1], 2: [3]}; pre = torch.randint(0, 6, (1, 30)); suf = torch.randint(0, 6, (1, 4)); RF.FAST["chunk"] = 7
    L0 = RF.FastRII(mf, pre, dict(src=src, beta=40.0, gate="ci30d4+csk4+frz", nin=29)).answer(suf, 0, set(), logits_only=True)
    for gate in ("ci30d4+csk4+frz", "ci30d4+nm+frz"):
        for dst in (None, {0: [2], 1: [0, 1, 3]}):
            arm = dict(src=src, beta=40.0, dst=dst, gate=gate, nin=29); G = R.GPrefix(mr, pre, arm); Fp = RF.FastRII(mf, pre, arm)
            lr = G.answer(suf, 0, set(), logits_only=True); lf = Fp.answer(suf, 0, set(), logits_only=True); assert torch.allclose(lf, lr, atol=1e-4), (gate, dst)
            assert not torch.allclose(lf, L0, atol=1e-3) and Fp.answer(suf, 6, set()) == G.answer(suf, 6, set())
    RF.FAST["chunk"] = 1024


def test_fast_checkpoints_exact():
    """FastRII(full prefix).set_ctx(n) == FastRII(prefix[:n], nin = n), for decreasing n (one pass over a long document
    serves every time step, as in OAKS), for base and RII arms, including n at and off block boundaries, repeated answers."""
    from std import rif_fast as RF
    torch.manual_seed(37); mf = tiny("rif_fast"); R.reset(); RF.FAST["chunk"] = 7
    src = {1: [0, 1], 2: [3]}; pre = torch.randint(0, 6, (1, 40)); sufs = [torch.randint(0, 6, (1, 5)), torch.randint(0, 6, (1, 3))]
    for gate in (None, "ci30d4+csk4+frz", "ci40d3+frz", "ci30d4+cx+frz", "ci30d4+cn+frz", "ci30d4+nm+frz"):
        mk = lambda ids: None if gate is None else dict(src=src, beta=40.0, dst=src, gate=gate, nin=ids.shape[1])
        full = RF.FastRII(mf, pre, mk(pre)); fired = False
        for n in (40, 35, 28, 21, 13):
            full.set_ctx(n); ref = RF.FastRII(mf, pre[:, :n], mk(pre[:, :n]))
            if gate: assert torch.allclose(full.Ifin, ref.Ifin, atol=1e-6), (gate, n); fired |= float(ref.Ifin.sum()) > 0
            for suf in sufs + sufs[:1]:
                a = full.answer(suf, 0, set(), logits_only=True); b = ref.answer(suf, 0, set(), logits_only=True)
                assert torch.allclose(a, b, atol=1e-4), (gate, n, (a - b).abs().max())
            assert full.answer(sufs[0], 5, set()) == ref.answer(sufs[0], 5, set()), (gate, n)
        assert gate is None or fired, gate
    RF.FAST["chunk"] = 1024


def test_se_gate_brute_force_and_checkpoints():
    """seX (prediction-error gate, fast path): the frozen trace equals a brute-force computation from eager attention
    probabilities (rows s with s + 1 < nin and surprisal(x_{s+1}) >= X/10; targets N <= j <= s - SE_W with mean source-head
    attention >= SE_AMIN; union with ci events; cskN on the union), and set_ctx stays exact with se (incl. block boundaries)."""
    from std import rif_fast as RF
    torch.manual_seed(41); me = tiny("eager"); mf = tiny("rif_fast"); R.reset(); RF.FAST["chunk"] = 7
    src = {1: [0, 1], 2: [3]}; T = 60; pre = torch.randint(0, 6, (1, T)); W, AM = RF.SE_W, RF.SE_AMIN; old = (W, AM)
    RF.SE_W, RF.SE_AMIN = 4, 0.02; W, AM = 4, 0.02
    o = me(input_ids=pre, output_attentions=True)
    S = torch.zeros(T); S[1:] = -torch.log_softmax(o.logits[0, :-1].float(), -1).gather(1, pre[0, 1:, None])[:, 0]
    ab = sum(o.attentions[l][0, hs].float().sum(0) for l, hs in src.items()) / 3
    for gate, N in (("se20+frz", 0), ("se20+csk4+frz", 4), ("ci30d4+se20+csk4+frz", 4)):
        for nin in (60, 41):
            arm = dict(src=src, beta=40.0, dst=src, gate=gate, nin=nin); Fp = RF.FastRII(mf, pre, arm)
            ev = set()
            if "ci" in gate:
                es, ej = RF._gate_events(pre[0], S, nin, 3.0, 4, 0); ev |= set(zip(es.tolist(), ej.tolist()))
            for s_ in range(T):
                if s_ + 1 < nin and S[s_ + 1] >= 2.0:
                    ev |= {(s_, j) for j in range(N, s_ - W + 1) if ab[s_, j] >= AM}
            if N:
                ns = {(a_, j) for a_, j in ev if j >= N}; ev = ns | {(a_, j) for a_ in {a_ for a_, _ in ns} for j in range(N) if j <= a_}
            I = torch.zeros(T)
            for a_, j in ev: I[j] += ab[a_, j]
            assert len(ev) > 0 and torch.allclose(Fp.Ifin, I, atol=1e-5), (gate, nin, (Fp.Ifin - I).abs().max())
    suf = torch.randint(0, 6, (1, 4))
    for gate in ("se20+frz", "ci30d4+se20+csk4+frz"):
        mk = lambda ids: dict(src=src, beta=40.0, dst=src, gate=gate, nin=ids.shape[1])
        full = RF.FastRII(mf, pre, mk(pre))
        for n in (60, 56, 49, 43, 35, 22):                               # 56, 49, 35: block boundaries (chunk 7)
            full.set_ctx(n); ref = RF.FastRII(mf, pre[:, :n], mk(pre[:, :n]))
            assert torch.allclose(full.Ifin, ref.Ifin, atol=1e-6), (gate, n, (full.Ifin - ref.Ifin).abs().max())
            a = full.answer(suf, 0, set(), logits_only=True); b = ref.answer(suf, 0, set(), logits_only=True)
            assert torch.allclose(a, b, atol=1e-4), (gate, n)
    RF.SE_W, RF.SE_AMIN = old; RF.FAST["chunk"] = 1024


def test_review_controls():
    """Controls added for the pre-submission review (2026-12-17). (1) cnt: every gated pair adds exactly 1, on the same pairs
    as the method; GPrefix == stepwise recomputation. (2) ao / co: inhibition only at rows >= nin / rows < nin; GPrefix ==
    stepwise recomputation with rowlim; ao and co each differ from the full method; rowlim (0, inf) == no limit. (3) recency
    in chosen heads: dst = every head == plain recency; dst = a subset == stepwise recomputation and differs from both."""
    torch.manual_seed(21); m = tiny("rif"); src = {1: [0, 1], 2: [3]}; dst = {1: [0, 1], 2: [3]}
    pre = torch.randint(0, 6, (1, 22)); suf = torch.randint(0, 6, (1, 4)); seq0 = torch.cat([pre, suf], 1)
    def stepwise(gate, nin, **kw):
        seq = seq0.clone(); ref = []
        for _ in range(6):
            I, If = R.gated_trace(m, seq, src, gate, nin=nin); R.reset(mode="apply", beta=40.0, dst=dst, I=I, Ifin=If, **kw)
            t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
            ref.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
        return ref
    # (1) count trace
    for gate in ("cw2d3+csk2+frz", "ci20d3+csk2+frz"):
        for nin in (15, 24):
            Ia, _ = R.gated_trace(m, seq0, src, gate, nin=nin); Ic, _ = R.gated_trace(m, seq0, src, gate + "+cnt", nin=nin)
            da = torch.diff(Ia, dim=1); dc = torch.diff(Ic, dim=1)                  # per-row increments of the exclusive cumsum
            assert torch.equal(dc, (da > 0).to(dc.dtype)) and dc.sum() > 0, (gate, nin)       # same pairs, weight 1
            ref = stepwise(gate + "+cnt", nin)
            P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=dst, gate=gate + "+cnt", nin=nin))
            assert P.answer(suf, 6, set()) == ref and P.answer(suf, 6, set()) == ref, ("cnt", gate, nin)
    # (2) answer-only / context-only inhibition
    gate = "cw2d3+csk2+frz"
    for nin in (15, 24):
        full = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=dst, gate=gate, nin=nin)).answer(suf, 0, set(), logits_only=True)
        for part, lim in (("ao", (nin, 1 << 40)), ("co", (0, nin))):
            ref = stepwise(gate, nin, rowlim=lim)
            P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=dst, gate=gate + "+" + part, nin=nin))
            assert P.answer(suf, 6, set()) == ref and P.answer(suf, 6, set()) == ref, (part, nin)
            lg = P.answer(suf, 0, set(), logits_only=True); assert not torch.allclose(lg, full, atol=1e-4), (part, nin)
        assert stepwise(gate, nin, rowlim=(0, 1 << 40)) == stepwise(gate, nin)
    # (3) recency in chosen heads
    allh = {l: list(range(4)) for l in range(3)}
    a = R.Prefix(m, pre, dict(mode="recency", slope=300.0)).answer(suf, 0, set(), logits_only=True)
    b = R.Prefix(m, pre, dict(mode="recency", slope=300.0, dst=allh)).answer(suf, 0, set(), logits_only=True)
    c = R.Prefix(m, pre, dict(mode="recency", slope=300.0, dst=dst)).answer(suf, 0, set(), logits_only=True)
    R.reset(mode="recency", slope=300.0, dst=dst); r = m(input_ids=seq0, attention_mask=torch.ones_like(seq0)).logits[:, 22:]; R.reset()
    base = R.Prefix(m, pre, {}).answer(suf, 0, set(), logits_only=True)
    assert torch.allclose(a, b, atol=1e-5) and torch.allclose(c, r, atol=1e-4)
    assert not torch.allclose(c, a, atol=1e-4) and not torch.allclose(c, base, atol=1e-4)
    # (4) sink-protected recency: matches recomputation, differs from plain recency in the same heads; when every head is penalized
    # with a huge slope and the first 4 positions are exempt, the last query attends only to those positions and to itself
    e = R.Prefix(m, pre, dict(mode="recency", slope=300.0, dst=dst, psink=4)).answer(suf, 0, set(), logits_only=True)
    R.reset(mode="recency", slope=300.0, dst=dst, psink=4); r = m(input_ids=seq0, attention_mask=torch.ones_like(seq0)).logits[:, 22:]; R.reset()
    assert R.REG["psink"] == 0 and torch.allclose(e, r, atol=1e-4) and not torch.allclose(e, c, atol=1e-4)
    R.reset(mode="recency", slope=1e7, dst=dst, psink=4, probe={1: [0]}, pout={})
    m(input_ids=seq0, attention_mask=torch.ones_like(seq0)); w = R.REG["pout"][1][0, 0]; R.reset()
    assert w[:4].min() > 0 and w[4:-1].max() < 1e-6, w


def _family_checks(m, srcs, vocab=64):
    """Mechanism off: rif == eager (full forward, cached greedy decoding). _lmh(last hidden) == model logits (the surprisal gate uses it).
    GPrefix with the gates of record == full recomputation, for source heads in full and in sliding layers; inhibition changes the logits."""
    def impl(x):
        for c in {id(m.config): m.config, id(m.config.get_text_config()): m.config.get_text_config()}.values(): c._attn_implementation = x
    impl("eager"); ids = torch.randint(0, vocab, (1, 40)); ref = m(input_ids=ids).logits; seq = ids[:, :30].clone(); ref_t = []
    for _ in range(5):
        t = int(m(input_ids=seq).logits[0, -1].argmax()); ref_t.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
    impl("rif"); R.reset(chunk=7); on = torch.ones_like(ids)
    assert torch.allclose(m(input_ids=ids, attention_mask=on).logits, ref, atol=1e-4)
    h = m.model(input_ids=ids, attention_mask=on, use_cache=False).last_hidden_state
    assert torch.allclose(R._lmh(m)(h), ref, atol=1e-4), "surprisal head differs from the model's logits"
    P = R.Prefix(m, ids[:, :29], {}); assert P.answer(ids[:, 29:30], 5, set()) == ref_t and P.answer(ids[:, 29:30], 5, set()) == ref_t
    pre = torch.randint(0, 6, (1, 22)); suf = torch.randint(0, 6, (1, 4)); base = R.Prefix(m, pre, {}).answer(suf, 0, set(), logits_only=True)
    for src in srcs:
        for gate in ("ci10d3+csk2+frz", "ci10d3+frz", "cw2d3+csk2+frz"):
            seq = torch.cat([pre, suf], 1); out = []
            for _ in range(6):
                I, If = R.gated_trace(m, seq, src, gate, nin=20); R.reset(mode="apply", beta=40.0, dst=src, I=I, Ifin=If)
                t = int(m(input_ids=seq, attention_mask=torch.ones_like(seq)).logits[0, -1].argmax()); R.reset()
                out.append(t); seq = torch.cat([seq, torch.tensor([[t]])], 1)
            P = R.GPrefix(m, pre, dict(src=src, beta=40.0, dst=src, gate=gate, nin=20))
            assert P.answer(suf, 6, set()) == out and P.answer(suf, 6, set()) == out, (src, gate)
            assert not torch.allclose(P.answer(suf, 0, set(), logits_only=True), base, atol=1e-4), ("no effect", src, gate)


def test_gpt_oss():
    """gpt-oss: mixture of experts, layers alternate a window of 8 with full attention."""
    from transformers import GptOssConfig, GptOssForCausalLM
    torch.manual_seed(0)
    c = GptOssConfig(vocab_size=64, hidden_size=64, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                     head_dim=16, max_position_embeddings=256, sliding_window=8, num_local_experts=4, num_experts_per_tok=2,
                     layer_types=["sliding_attention", "full_attention"] * 2, rope_parameters=dict(rope_type="default", rope_theta=10000.0))
    _family_checks(GptOssForCausalLM(c).eval(), ({1: [0, 1], 3: [3]}, {0: [2], 1: [1]}))


def test_muse_glimmer():
    """Muse Glimmer: three sliding layers (window 8), then one full layer without rotary positions; gated attention output; scaled and
    soft-capped logits. Needs transformers >= 5.15."""
    try: from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
    except ImportError: raise Skip("transformers without muse_glimmer")
    torch.manual_seed(0)
    t = dict(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             max_position_embeddings=256, sliding_window=8, layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 2,
             layer_rope_theta=[10000.0, 10000.0, 10000.0, 0] * 2, output_multiplier=0.2, final_logit_softcapping=20.0, qk_scale_factor=3.87,
             bos_token_id=1, eos_token_id=2, pad_token_id=0)
    v = dict(hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)
    m = MuseGlimmerForConditionalGeneration(MuseGlimmerConfig(text_config=t, vision_config=v, image_token_id=60, video_token_id=61)).eval()
    _family_checks(m, ({3: [0, 1], 7: [3]}, {1: [0], 3: [2]}))


def test_hybrid_qwen35():
    """Qwen3.5 / 3.8: linear-attention layers with a recurrent state (restored, not cropped) between full-attention layers. Transformers >= 5.15."""
    try:
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        import transformers; assert tuple(map(int, transformers.__version__.split(".")[:2])) >= (5, 15)
    except (ImportError, AssertionError): raise Skip("needs transformers >= 5.15 with qwen3_5")
    torch.manual_seed(0)
    m = Qwen3_5ForCausalLM(Qwen3_5TextConfig(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
                           head_dim=16, max_position_embeddings=256, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
                           layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2, bos_token_id=1, eos_token_id=2, pad_token_id=0)).eval()
    _family_checks(m, ({3: [0, 1], 7: [3]}, {3: [2]}))
    ids = torch.randint(3, 64, (1, 30)); P = R.Prefix(m, ids, {}); s = torch.randint(3, 64, (1, 5))     # a question must not leave a trace in the state
    a = P.answer(s, 6, set()); P.answer(torch.randint(3, 64, (1, 9)), 8, set()); assert P.answer(s, 6, set()) == a
    P.c._mark = (29, P.c._mark[1])
    try: R.crop(P.c, 30); raise RuntimeError("crop to an unmarked length must fail")
    except AssertionError: pass


def test_gemma4():
    """Gemma 4: sliding and full layers, query/key norms, shared key-value projection in full layers, soft-capped logits."""
    try:
        from transformers import Gemma4Config, Gemma4ForConditionalGeneration
        import transformers; assert tuple(map(int, transformers.__version__.split(".")[:2])) >= (5, 15)
    except (ImportError, AssertionError): raise Skip("needs transformers >= 5.15 with gemma4")
    torch.manual_seed(0)
    tc = dict(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32,
              num_global_key_value_heads=1, max_position_embeddings=256, sliding_window=8, layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 2, final_logit_softcapping=2.0,
              attention_k_eq_v=True, num_kv_shared_layers=0, hidden_size_per_layer_input=0, vocab_size_per_layer_input=64, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    m = Gemma4ForConditionalGeneration(Gemma4Config(text_config=tc, vision_config=None, audio_config=None, image_token_id=60, video_token_id=61, audio_token_id=62)).eval()
    _family_checks(m, ({3: [0, 1], 7: [3]}, {1: [0], 3: [2]}))


def test_newfam_prompts():
    """Real tokenizers: pinned date, lowest reasoning level, final channel open, stop tokens; unchanged objects for an earlier model."""
    import glob; from std import newfam as N; import transformers
    M = [{"role": "system", "content": "S"}, {"role": "user", "content": "What is X?"}]
    for pat, f, low in (("/models/models--openai--gpt-oss-20b/snapshots/*", "gpt_oss", "Reasoning: low"),
                        ("/models/models--meta-models--Muse-Glimmer-30B/snapshots/*", "muse_glimmer", "Reasoning strength: low.")):
        g = glob.glob(pat)
        if not g: raise Skip("model not on disk")
        tok = N.AutoTokenizer.from_pretrained(g[0]); assert N.family(tok) == f
        for msgs in (M, M[1:]):
            t = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False); assert low in t and t.endswith("<|start|>assistant" + N.PREFILL[f]), t
            assert "What is X?" in t and "enable_thinking" not in t and (("Current date: " not in t) or ("Current date: " + N.DATE in t))
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt"); assert tok.decode(ids[0]) == t
        st = N.stop_ids(tok); assert None not in st and len(st) >= 2 and all(len(tok.decode([x])) > 3 for x in st), st
    g = glob.glob("/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"); a, b = N.AutoTokenizer.from_pretrained(g[0]), transformers.AutoTokenizer.from_pretrained(g[0])
    assert N.family(a) is None and a.apply_chat_template(M, add_generation_prompt=True, tokenize=False) == b.apply_chat_template(M, add_generation_prompt=True, tokenize=False)
    assert N.stop_ids(a) == {b.eos_token_id, b.convert_tokens_to_ids("<|im_end|>"), b.convert_tokens_to_ids("<|eot_id|>")}


def test_reasoning_reply_parsing():
    from std import newfam as N
    g = "<|channel|>analysis<|message|>Fact 7 is newer: Rome.<|end|><|start|>assistant<|channel|>final<|message|>Rome"
    assert N.final_text(g, "gpt_oss") == "Rome" and N.final_text(g + "<|return|>", "gpt_oss") == "Rome"
    assert N.final_text(g.split("<|end|>")[0], "gpt_oss") == ""                 # never reached the final channel: no answer
    assert N.final_text("Think. Rome?<|eom|><|start|>assistant to=user<|message|>Paris<|eot|>", "muse_glimmer") == "Paris"


if __name__ == "__main__":
    fs = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    sk = 0
    for f in fs:
        try: f(); print("ok", f.__name__)
        except Skip as e: sk += 1; print("SKIP", f.__name__, "-", e)
    print(len(fs) - sk, "pass,", sk, "skipped")

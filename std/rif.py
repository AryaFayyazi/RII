"""Retrieval-induced inhibition (RII) for pretrained HF decoder LMs (Qwen2 / Llama attention interface).

Neuroscience: retrieval-induced forgetting (Anderson, Bjork & Bjork 1994) and its neural signature (Wimber et al. 2015):
when a cue reactivates an old association while a new one is being encoded, the reactivated trace is suppressed.
In a transformer, induction ("retrieval") heads do the reactivation: when a key reappears, they attend to what followed
it last time, i.e. the old value. RII suppresses whatever the retrieval heads have retrieved:

    pass 1 ("collect"): unmodified forward; abar[s, j] = mean over retrieval heads of attention from query s to key j
    I[t, j] = sum_{s<t} abar[s, j]                       (causal: query t only sees retrievals made before it)
    pass 2 ("apply"):   scores[h, t, j] -= beta * I[t, j]  (in the chosen heads; generated tokens use I at prompt end)

Controls in the same function: "recency" (scores -= slope * (t - j) / 1000, the obvious alternative), and RII driven by
other head sets (random heads; all heads). Attention runs in fp32, chunked over queries.
"""
import torch
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

SAMPLE = {"cfg": None, "gen": None}   # decoding in Prefix/GPrefix.answer (and pi_run): cfg None = greedy (default; every result
                                      # before P28); cfg (temp, top_p, top_k) = sampling with CPU torch.Generator SAMPLE["gen"]


def dst_spec(spec, src, n_heads, flat=None):
    """Where inhibition is applied (the trace always comes from src): 'src' -> the src heads; 'all' -> every head (None);
    'L12.13' -> every head of layers 12 and 13 (P29: causal-layer destinations); 'top64' -> the 64 heads of highest retrieval score
    (flat: head indices by decreasing score). Any other name is an error."""
    if spec == "src": return src
    if spec == "all": return None
    if spec.startswith("top"):
        assert flat is not None, "topN needs the ranking of the heads"; d = {}
        for i in flat[:int(spec[3:])]: d.setdefault(int(i) // n_heads, []).append(int(i) % n_heads)
        return d
    assert spec.startswith("L"), spec
    return {int(l): list(range(n_heads)) for l in spec[1:].split(".")}


def pick(logits):
    """Next token [B, 1] from last-position logits [B, V]: greedy unless SAMPLE["cfg"] is set (temperature, nucleus top-p, top-k)."""
    cfg = SAMPLE["cfg"]
    if cfg is None: return logits.argmax(-1, keepdim=True)
    t, p, k = cfg; v, ix = (logits.float() / t).topk(int(k), -1); pr = v.softmax(-1)
    pr[(pr.cumsum(-1) - pr) > p] = 0                                     # keep the smallest prefix with mass >= p
    j = torch.multinomial((pr / pr.sum(-1, keepdim=True)).cpu(), 1, generator=SAMPLE["gen"]).to(ix.device)
    return ix.gather(-1, j)

REG = dict(mode="off",        # off | collect | apply | score
           src=None,          # {layer: [heads]} whose attention drives the trace (collect)
           dst=None,          # {layer: [heads]} that receive the inhibition; None = all heads of all layers
           beta=0.0, slope=0.0,
           acc=None, nsrc=0,  # collect accumulators: acc [B,T,T] (sum of src attention), number of src heads
           I=None, Ifin=None, # apply: I [B,T0,T0] (exclusive cumulative), Ifin [B,T0] (sum over all prompt queries)
           period=0, score=None,  # induction scoring on repeated random tokens
           rel=False,         # collect into acc rows 0..Q-1 (decode steps) instead of absolute rows
           abl=None,
           Ioff=0,            # absolute query position of row 0 of I (prefix continuation)
           Iincl=False,       # I holds the inclusive cumsum C; query t uses C[t-1] (saves a T x T copy)
           sinkcap=None,      # apply: (N, X) caps the inhibition bias on positions < N at X logits (gate part capX)
           rowlim=None,       # apply: (lo, hi) inhibits only query rows lo <= t < hi (review controls: gate parts ao / co)
           psink=0,           # recency: the first `psink` positions get no penalty (sink-protected recency, arm rechs)
           W=0, sinks=4,      # "window" mode: keys older than W positions are masked, except the first `sinks` (StreamingLLM-style)          # {layer: [heads]} whose output is zeroed (head-ablation control); independent of mode
           chunk=1024,
           hh=None,           # "h2ocol" mode: {layer: [B,H,L]} accumulated attention per key (H2O heavy-hitter score)
           keep=None,         # "h2o" mode: {layer: bool [B,H,T0]} prefix keys kept per head; other prefix keys are masked
           nosink=0,          # persistent (not cleared by reset): the first `nosink` positions never accumulate trace
           onlysink=0)        # persistent control: ONLY the first `onlysink` positions accumulate trace (sink-masking control)


def _sync_then_empty(_empty=torch.cuda.empty_cache):
    """empty_cache that first waits for every device. A model split over two GPUs returns before the second one has finished; with
    expandable segments, memory released at that moment is unmapped while it is still in use (illegal memory access, jobs 76455, 76531, 76532)."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for i in range(torch.cuda.device_count()): torch.cuda.synchronize(i)
    _empty()


if torch.cuda.empty_cache.__name__ != "_sync_then_empty": torch.cuda.empty_cache = _sync_then_empty


_DEVC = {}


def _on(t, dev):
    """t on device dev (multi-device models, e.g. device_map over 2 GPUs); identity on a single device. Cached until reset()."""
    if t is None or t.device == dev: return t
    k = (id(t), dev)
    if k not in _DEVC: _DEVC[k] = t.to(dev)
    return _DEVC[k]


def _lmh(model):
    """lm_head that accepts / returns tensors on the caller's device (identity wrapper on a single device)."""
    c = model.config.get_text_config(); mult, cap = getattr(c, "output_multiplier", None), getattr(c, "final_logit_softcapping", None)
    head = model.lm_head
    if mult is None and cap is not None:                  # Gemma 4: cap * tanh(logits / cap)
        head = lambda x: cap * torch.tanh(model.lm_head(x) / cap)
    if mult is not None and cap is not None:              # Muse Glimmer: its forward applies cap * tanh(mult * logits / cap) after lm_head
        head = lambda x: cap * torch.tanh(model.lm_head(x) * mult / cap)
    if not getattr(model, "hf_device_map", None): return head
    W = model.lm_head.weight
    return lambda x: head(x.to(W.device)).to(x.device)


def new_cache(model):
    """Cache for shared-prefix decoding. Plain KV layers for every attention-only model (as before); for hybrid models (linear-attention
    layers with a recurrent state, e.g. Qwen3.5 / 3.8) the cache classes of the model."""
    from transformers import DynamicCache
    c = model.config.get_text_config(); return DynamicCache(config=c) if "linear_attention" in (getattr(c, "layer_types", None) or []) else DynamicCache()


def _rec(cache): return [l for l in cache.layers if hasattr(l, "recurrent_states")]


def mark(cache):
    """Remember the recurrent states at the current length: unlike keys and values they cannot be cut back, only restored (crop)."""
    cl = lambda d: {k: None if v is None else v.clone() for k, v in d.items()}
    if _rec(cache): cache._mark = (cache.get_seq_length(), [(cl(l.conv_states), cl(l.recurrent_states)) for l in _rec(cache)])


def crop(cache, n):
    """Keep the first n positions of a KV cache. transformers >= 5.15 accepts only the (negative) number of positions to drop.
    Hybrid models: n must be the marked length; the recurrent states of that length are restored."""
    d = cache.get_seq_length() - n; rec = _rec(cache)
    if not rec:
        if d > 0: cache.crop(-d)
        return
    m = getattr(cache, "_mark", None); assert m is not None and m[0] == n, "hybrid model: crop only to the marked length"
    for l in cache.layers:
        if not hasattr(l, "recurrent_states") and d > 0: l.crop(-d)
    for l, (cv, rc) in zip(rec, m[1]):
        l.conv_states = {k: None if v is None else v.clone() for k, v in cv.items()}; l.recurrent_states = {k: None if v is None else v.clone() for k, v in rc.items()}
    assert cache.get_seq_length() == n


def reset(**kw):
    _DEVC.clear()
    REG.update(mode="off", src=None, dst=None, beta=0.0, slope=0.0, acc=None, nsrc=0, I=None, Ifin=None, period=0, score=None,
               rel=False, abl=None, Ioff=0, Iincl=False, W=0, sinks=4, psink=0, sinkcap=None, rowlim=None, probe=None, pout=None, hh=None, keep=None)
    REG.update(kw)


def rif_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    li = module.layer_idx
    B, H, Q, D = query.shape; G, L = key.shape[1], key.shape[2]; r = H // G
    k_ = (key.repeat_interleave(r, 1) if r > 1 else key).float()
    v_ = (value.repeat_interleave(r, 1) if r > 1 else value).float()
    q = query.float()
    mask = None if attention_mask is None else attention_mask[:, :, :, :L]     # converted per chunk (memory; same values)
    off = L - Q                                                # absolute position of the first query
    mode = REG["mode"]; C = REG["chunk"]
    dst = REG["dst"]; dheads = None if dst is None else dst.get(li, [])
    out = torch.empty(B, H, Q, D, device=q.device, dtype=torch.float32)
    for c0 in range(0, Q, C):
        c1 = min(Q, c0 + C)
        s = torch.matmul(q[:, :, c0:c1], k_.transpose(2, 3)) * scaling
        if mask is not None: s = s + mask[:, :, c0:c1].float()
        if mode == "apply" and REG["beta"] != 0 and (dheads is None or len(dheads)):
            I_, If_ = _on(REG["I"], q.device), _on(REG["Ifin"], q.device)
            Io = REG["Ioff"]; R_, Lc = I_.shape[1], min(I_.shape[-1], L); Lf = min(If_.shape[-1], L)
            rows = torch.arange(off + c0, off + c1, device=q.device)
            bias = q.new_zeros(B, c1 - c0, L)
            inp = (rows >= Io) & (rows < Io + R_)
            if inp.any():
                if REG["Iincl"]:
                    ri = rows[inp] - Io - 1; ok = ri >= 0
                    bias[:, inp.nonzero().squeeze(1)[ok], :Lc] = I_[:, ri[ok]][:, :, :Lc]
                else: bias[:, inp, :Lc] = I_[:, rows[inp] - Io][:, :, :Lc]
            if (rows >= Io + R_).any(): bias[:, rows >= Io + R_, :Lf] = If_[:, None, :Lf]
            b = REG["beta"] * bias[:, None]
            if REG["sinkcap"] is not None: b[..., :REG["sinkcap"][0]] = b[..., :REG["sinkcap"][0]].clamp(max=REG["sinkcap"][1])
            if REG["rowlim"] is not None:                  # review control: inhibit only query rows in [lo, hi)
                lo, hi = REG["rowlim"]; b = b * ((rows >= lo) & (rows < hi)).to(b.dtype)[None, None, :, None]
            if dheads is None: s = s - b
            else: s[:, dheads] = s[:, dheads] - b
        if mode == "recency" and REG["slope"] != 0:
            tq = torch.arange(off + c0, off + c1, device=q.device, dtype=torch.float32)
            tk = torch.arange(L, device=q.device, dtype=torch.float32)
            pen = REG["slope"] * (tq[:, None] - tk[None, :]).clamp_min(0) / 1000.0
            if REG["psink"]: pen[:, :REG["psink"]] = 0
            if dheads is None: s = s - pen                 # dst: recency only in these heads (review control: same 16 heads)
            elif len(dheads): s[:, dheads] = s[:, dheads] - pen
        if mode == "window" and REG["W"] > 0:
            tq = torch.arange(off + c0, off + c1, device=q.device)[:, None]; tk = torch.arange(L, device=q.device)[None, :]
            s = s.masked_fill((tq - tk >= REG["W"]) & (tk >= REG["sinks"]), float("-inf"))
        if mode == "h2o":                                    # evicted prefix keys (per head) are invisible
            K = _on(REG["keep"][li], q.device); T0 = K.shape[-1]
            s[..., :T0] = s[..., :T0].masked_fill(~K[:, :, None, :], float("-inf"))
        sk = getattr(module, "sinks", None)                  # gpt-oss: a learned logit per head that absorbs attention but is no position;
        if torch.is_tensor(sk):                              # it is never inhibited and never enters the trace
            w = torch.softmax(torch.cat([s, sk.float().view(1, H, 1, 1).expand(B, H, c1 - c0, 1)], -1), -1)[..., :-1]
        else: w = torch.softmax(s, -1)
        if mode == "h2ocol":
            REG["hh"][li] = REG["hh"].get(li, 0) + w.sum(2)
        if REG["probe"] is not None and li in REG["probe"] and c1 == Q:   # diagnostic: attention of probed heads, last query row
            REG["pout"][li] = w[:, REG["probe"][li], -1].float().cpu()
        if mode == "collect" and REG["src"] is not None and li in REG["src"]:
            r0 = c0 if REG["rel"] else off + c0
            REG["acc"][:, r0:r0 + (c1 - c0), :L] += w[:, REG["src"][li]].sum(1).to(REG["acc"].device)
            if REG["nosink"]: REG["acc"][:, r0:r0 + (c1 - c0), :REG["nosink"]] = 0   # sinks are not memories
            if REG["onlysink"]: REG["acc"][:, r0:r0 + (c1 - c0), REG["onlysink"]:L] = 0   # control: inhibit sinks only
        if mode == "score":
            P = REG["period"]; t = torch.arange(off + c0, off + c1, device=q.device)
            ok = t >= P + 1                                     # second copy: induction target is t - P + 1
            if ok.any():
                idx = (t[ok] - P + 1)
                vals = w[:, :, ok.nonzero().squeeze(1), :].gather(-1, idx[None, None, :, None].expand(B, H, -1, 1)).squeeze(-1)
                REG["score"].setdefault(li, []).append(vals.sum(-1).sum(0))
        out[:, :, c0:c1] = torch.matmul(w, v_)
    if REG["abl"] is not None and REG["abl"].get(li): out[:, REG["abl"][li]] = 0
    return out.to(value.dtype).transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("rif", rif_attention)
AttentionMaskInterface.register("rif", eager_mask)


@torch.no_grad()
def prefill_trace(model, ids, src):
    """Pass 1: unmodified forward over the prompt; returns I [B,T,T] and Ifin [B,T] from the src heads' attention."""
    B, T = ids.shape
    nsrc = sum(len(v) for v in src.values())
    reset(mode="collect", src=src, acc=torch.zeros(B, T, T, device=ids.device))
    model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    abar = REG["acc"] / max(nsrc, 1)
    cum = abar.cumsum(1)
    I = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1)   # exclusive: I[t] = sum_{s<t} abar[s]
    reset()
    return I, cum[:, -1]


@torch.no_grad()
def induction_scores(model, n_layers, period=256, reps=4, seed=0, device="cuda", vocab=(1000, 20000)):
    """Mean attention from second-copy tokens to the token after their previous occurrence (standard induction score)."""
    g = torch.Generator().manual_seed(seed); tot = {}
    for _ in range(reps):
        x = torch.randint(vocab[0], vocab[1], (1, period), generator=g)
        ids = torch.cat([x, x], 1).to(device)
        reset(mode="score", period=period, score={})
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        for li, v in REG["score"].items():
            tot[li] = tot.get(li, 0) + (torch.stack(v).sum(0) / (period - 1)).to(ids.device)
    reset()
    z = torch.zeros_like(next(iter(tot.values())))        # layers without attention (hybrid models) score 0 and are never selected
    return torch.stack([tot[li] / reps if li in tot else z for li in range(n_layers)])   # [layers, heads]


@torch.no_grad()
def generate(model, ids, max_new, stop, src=None, beta=0.0, dst=None, online=True):
    """Greedy decoding under RII. online=True: the trace keeps accumulating over generated tokens (the mechanism as
    defined: query t is inhibited by sum_{s<t} abar[s] for every t), using a second, unmodified KV cache to obtain abar
    for each new token. online=False: generated tokens use the trace at the end of the prompt (pilot P0/P1).
    online="split" (exploratory): prompt positions keep the prompt-time trace; retrievals made while generating
    inhibit only generated positions (tests whether answer-time self-inhibition of the latest value causes errors)."""
    from transformers import DynamicCache
    B, T = ids.shape; dev = ids.device
    if src is None or beta == 0:
        reset(); cache = new_cache(model); out = []
        o = model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cache, use_cache=True); L = T
        nxt = o.logits[:, -1].argmax(-1, keepdim=True).to(dev)
        for _ in range(max_new):
            t = int(nxt)
            if t in stop: break
            out.append(t); L += 1
            o = model(input_ids=nxt, attention_mask=torch.ones(1, L, dtype=torch.long, device=dev), past_key_values=cache, use_cache=True)
            nxt = o.logits[:, -1].argmax(-1, keepdim=True).to(dev)
        return out
    nsrc = sum(len(v) for v in src.values())
    cc, ca = new_cache(model), new_cache(model)
    reset(mode="collect", src=src, acc=torch.zeros(B, T, T, device=dev))
    model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cc, use_cache=True)
    cum = (REG["acc"] / nsrc).cumsum(1)
    I = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1); Ifin = cum[:, -1]
    reset(mode="apply", beta=beta, dst=dst, I=I, Ifin=Ifin)
    o = model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=ca, use_cache=True); L = T
    nxt = o.logits[:, -1].argmax(-1, keepdim=True).to(dev); out = []
    for _ in range(max_new):
        t = int(nxt)
        if t in stop: break
        out.append(t); L += 1
        am = torch.ones(1, L, dtype=torch.long, device=dev)
        if online:   # retrieval row of the new token (position L-1) from the unmodified model
            reset(mode="collect", src=src, acc=torch.zeros(B, 1, L, device=dev), rel=True)
            model(input_ids=nxt, attention_mask=am, past_key_values=cc, use_cache=True)
            row = REG["acc"][:, 0] / nsrc
        reset(mode="apply", beta=beta, dst=dst, I=I, Ifin=Ifin)       # query L-1 sees sum over s < L-1
        o = model(input_ids=nxt, attention_mask=am, past_key_values=ca, use_cache=True)
        nxt = o.logits[:, -1].argmax(-1, keepdim=True).to(dev)
        if online == "split": row = row.clone(); row[:, :T] = 0   # answer-time retrievals inhibit only generated text
        if online: Ifin = torch.cat([Ifin, Ifin.new_zeros(B, 1)], 1) + row
    reset(); return out


def dola_layers(n, which):
    """DoLa candidate premature layers (HF transformers convention): <=40 layers: low = 0,2,..,n/2-2, high = n/2,..,n-2;
    otherwise low = 0..18 and high = n-20..n-2 (step 2). Index l = hidden state after l blocks (0 = embeddings)."""
    if n <= 40: return list(range(0, n // 2, 2)) if which == "low" else list(range(n // 2, n, 2))
    return list(range(0, 20, 2)) if which == "low" else list(range(n - 20, n, 2))


def dola_logits(model, o, which, alpha=0.1):
    """DoLa (Chuang et al. 2024): contrast the final layer with the premature layer of maximal Jensen-Shannon divergence;
    adaptive plausibility: tokens with final p < alpha * max p get -inf. Premature logits = lm_head(final_norm(h_l)) (logit lens)."""
    hs = o.hidden_states; n = len(hs) - 1; norm = model.get_decoder().norm; head = _lmh(model)
    fin = o.logits[:, -1].float().log_softmax(-1); pf = fin.exp(); best, bj = None, -1.0
    for l in dola_layers(n, which):
        h = hs[l][:, -1]; pre = head(norm(h.to(norm.weight.device)).to(h.device)).float().log_softmax(-1)
        M = 0.5 * (pf + pre.exp()); lM = M.clamp_min(1e-30).log()
        js = 0.5 * ((pf * (fin - lM)).sum(-1) + (pre.exp() * (pre - lM)).sum(-1)).mean().item()
        if js > bj: bj, best = js, pre
    out = fin - best
    return out.masked_fill(pf < alpha * pf.max(-1, keepdim=True).values, float("-inf"))


class Prefix:
    """Shared-prefix decoding (many questions over one long context). arm: dict with optional keys
    src/beta/dst (RII), mode/slope/W/sinks (single-pass attention modes), abl. The prefix is processed once; each
    continuation (suffix + greedy answer) runs on top of it and the caches are cropped back afterwards. Equivalent to
    generate()/plain decoding on prefix+suffix (tests/test_rif.py)."""

    @torch.no_grad()
    def __init__(self, model, ids, arm):
        from transformers import DynamicCache
        self.m, self.arm, self.T0 = model, dict(arm), ids.shape[1]
        self.rii = arm.get("src") is not None and arm.get("beta", 0) != 0
        self.base_kw = {k: arm[k] for k in ("mode", "slope", "W", "sinks", "abl", "dst", "psink") if k in arm}
        self.dola = arm.get("dola")
        if arm.get("mode") == "h2o":   # H2O (Zhang et al. 2023): after the context pass keep, per head, the heavy hitters
            # (largest accumulated attention) plus the most recent tokens; fractions hh (heavy) + rr (recent) of the context
            reset(mode="h2ocol", hh={}); model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            T = ids.shape[1]; nr = int(round(arm["rr"] * T)); nh = int(round(arm["hh"] * T)); keep = {}
            for li, sc in REG["hh"].items():
                k = torch.zeros_like(sc, dtype=torch.bool); k[..., T - nr:] = True
                if nh > 0: k.scatter_(-1, sc[..., :T - nr].topk(min(nh, T - nr), -1).indices, True)
                keep[li] = k
            reset(); self.base_kw = dict(mode="h2o", keep=keep, abl=arm.get("abl"))
        if self.rii:
            src = arm["src"]; self.nsrc = sum(len(v) for v in src.values()); B, T = ids.shape
            self.cc, self.ca = new_cache(model), new_cache(model)
            reset(mode="collect", src=src, acc=torch.zeros(B, T, T, device=ids.device), abl=arm.get("abl"))
            model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=self.cc, use_cache=True, logits_to_keep=1)
            C = REG["acc"]; reset(); C.div_(self.nsrc); torch.cumsum(C, 1, out=C); self.Ifin = C[:, -1].clone()
            reset(mode="apply", beta=arm["beta"], dst=arm.get("dst"), I=C, Iincl=True, Ifin=self.Ifin, abl=arm.get("abl"))
            model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=self.ca, use_cache=True, logits_to_keep=1)
            reset(); del C; mark(self.cc); mark(self.ca)
        else:
            self.c = new_cache(model); reset(**self.base_kw)
            model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=self.c, use_cache=True, logits_to_keep=1); mark(self.c)
        reset()

    def _lg(self, o):
        return o.logits[:, -1] if not self.dola else dola_logits(self.m, o, self.dola)

    def _collect(self, x, L):
        B, S = x.shape
        reset(mode="collect", src=self.arm["src"], acc=torch.zeros(B, S, L, device=x.device), rel=True, abl=self.arm.get("abl"))
        self.m(input_ids=x, attention_mask=torch.ones(B, L, dtype=torch.long, device=x.device), past_key_values=self.cc, use_cache=True)
        return REG["acc"] / self.nsrc

    @torch.no_grad()
    def answer(self, suf, max_new, stop, logits_only=False):
        """Greedy continuation of prefix + suf. logits_only=True: return the logits [B, S, V] of the suffix forward pass
        (position i predicts suf[i+1]; the last predicts the next token) and decode nothing (multiple-choice scoring)."""
        m, dev = self.m, suf.device; B, S = suf.shape; L = self.T0 + S; out = []
        if not self.rii:
            reset(**self.base_kw); hs = dict(output_hidden_states=True) if self.dola else {}
            o = m(input_ids=suf, attention_mask=torch.ones(B, L, dtype=torch.long, device=dev), past_key_values=self.c, use_cache=True, **hs)
            if logits_only:
                assert not self.dola, "logits_only: DoLa not supported"
                crop(self.c, self.T0); reset(); return o.logits
            nxt = pick(self._lg(o)).to(dev)
            for _ in range(max_new):
                t = int(nxt)
                if t in stop: break
                out.append(t); L += 1
                o = m(input_ids=nxt, attention_mask=torch.ones(1, L, dtype=torch.long, device=dev), past_key_values=self.c, use_cache=True, **hs)
                nxt = pick(self._lg(o)).to(dev)
            crop(self.c, self.T0); reset(); return out
        Rr = self._collect(suf, L)                                         # [B,S,L] retrieval rows of the suffix
        Ipad = torch.cat([self.Ifin, self.Ifin.new_zeros(B, S)], 1)
        cum = Rr.cumsum(1); Isuf = Ipad[:, None] + torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1)
        Ifin = Ipad + cum[:, -1]
        reset(mode="apply", beta=self.arm["beta"], dst=self.arm.get("dst"), I=Isuf, Ioff=self.T0, Ifin=Ifin, abl=self.arm.get("abl"))
        o = m(input_ids=suf, attention_mask=torch.ones(B, L, dtype=torch.long, device=dev), past_key_values=self.ca, use_cache=True)
        if logits_only: crop(self.cc, self.T0); crop(self.ca, self.T0); reset(); return o.logits
        nxt = pick(o.logits[:, -1]).to(dev)
        for _ in range(max_new):
            t = int(nxt)
            if t in stop: break
            out.append(t); L += 1
            row = self._collect(nxt, L)[:, 0]
            reset(mode="apply", beta=self.arm["beta"], dst=self.arm.get("dst"), I=Ifin[:, None], Ioff=L - 1, Ifin=Ifin, abl=self.arm.get("abl"))
            o = m(input_ids=nxt, attention_mask=torch.ones(1, L, dtype=torch.long, device=dev), past_key_values=self.ca, use_cache=True)
            nxt = pick(o.logits[:, -1]).to(dev)
            Ifin = torch.cat([Ifin, Ifin.new_zeros(B, 1)], 1) + row
        crop(self.cc, self.T0); crop(self.ca, self.T0); reset(); return out


# ---------------------------------------------------------------------------------------------------------------------
# Prediction-error-gated RII (exploratory variant). Reconsolidation: a reactivated memory is destabilised only when the
# reactivation is followed by a mismatch (prediction error). Here: the retrieval of key j at query s inhibits j only if
# the token that actually follows s differs from the retrieved token, i.e. abar[s, j] * 1[x_{s+1} != x_j].
# Confirming re-mentions (the question listing a key, the model's own answer repeating a value) then cause no inhibition.
def _gate_(acc, ids, r_hi, C=1024):
    """In place: acc[:, s, j] *= (ids[s+1] != ids[j]) for rows s < r_hi (ids: [B, L])."""
    for r0 in range(0, r_hi, C):
        r1 = min(r_hi, r0 + C)
        acc[:, r0:r1, :ids.shape[1]] *= (ids[:, r0 + 1:r1 + 1, None] != ids[:, None, :]).to(acc.dtype)


@torch.no_grad()
def prefill_trace_pe(model, ids, src):
    """Gated pass 1 over a complete sequence: I [B,T,T] exclusive cumsum of gated rows (row T-1 has no next token: 0)."""
    B, T = ids.shape; nsrc = sum(len(v) for v in src.values())
    reset(mode="collect", src=src, acc=torch.zeros(B, T, T, device=ids.device))
    model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    acc = REG["acc"]; reset(); acc.div_(nsrc); _gate_(acc, ids, T - 1); acc[:, T - 1] = 0
    cum = acc.cumsum(1); I = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1)
    return I, cum[:, -1]


@torch.no_grad()
def generate_pe(model, ids, max_new, stop, src, beta, dst=None):
    """Greedy decoding under prediction-error-gated RII (online; a row is gated once its next token is known)."""
    from transformers import DynamicCache
    B, T = ids.shape; dev = ids.device; nsrc = sum(len(v) for v in src.values())
    cc, ca = new_cache(model), new_cache(model)
    reset(mode="collect", src=src, acc=torch.zeros(B, T, T, device=dev))
    model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cc, use_cache=True)
    acc = REG["acc"]; reset(); acc.div_(nsrc); _gate_(acc, ids, T - 1)
    pending = acc[:, T - 1].clone(); acc[:, T - 1] = 0
    cum = acc.cumsum(1); I = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1); Ifin = cum[:, -1].clone(); del cum, acc
    reset(mode="apply", beta=beta, dst=dst, I=I, Ifin=Ifin)
    o = model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=ca, use_cache=True); L = T
    nxt = o.logits[:, -1].argmax(-1, keepdim=True).to(dev); out = []; allids = ids.clone()
    for _ in range(max_new):
        t = int(nxt)
        if t in stop: break
        out.append(t); L += 1
        Ifin = Ifin + pending * (allids != t).to(Ifin.dtype)            # row L-2 is followed by t
        allids = torch.cat([allids, nxt], 1); am = torch.ones(1, L, dtype=torch.long, device=dev)
        reset(mode="collect", src=src, acc=torch.zeros(B, 1, L, device=dev), rel=True)
        model(input_ids=nxt, attention_mask=am, past_key_values=cc, use_cache=True)
        pending = REG["acc"][:, 0] / nsrc
        reset(mode="apply", beta=beta, dst=dst, I=I, Ifin=Ifin)
        o = model(input_ids=nxt, attention_mask=am, past_key_values=ca, use_cache=True)
        nxt = o.logits[:, -1].argmax(-1, keepdim=True).to(dev)
        Ifin = torch.cat([Ifin, Ifin.new_zeros(B, 1)], 1)
    reset(); return out


# ---------------------------------------------------------------------------------------------------------------------
# Prediction-gated RII ("reconsolidation gate"). Cue-specific retrieval-induced forgetting suppresses a competitor only
# when the cue reactivates it as the expected continuation (Anderson & Spellman 1995), and reconsolidation destabilises a
# reactivated memory only after a prediction error (Sevenster, Beckers & Kindt 2013). Row s of the trace becomes
#     w[s, j] = abar[s, j] * g[s, j],   g = 1[x_{s+1} != x_j]                         (gate="pe")
#                                       g = p_model(x_j | x_<=s) * 1[x_{s+1} != x_j]   (gate="pred")
# p_model is the unmodified model's next-token probability at s. With "pred", a token is inhibited only if the retrieval
# made the model *predict* it there and the text then contradicted it; a re-mention of an entity in another relation
# (which re-retrieves an old fact without predicting its object) causes almost no inhibition.
# Row s is used only by queries t > s, which know x_{s+1}: the gate is causal. Implemented in GPrefix (prefix decoding).
def _parts(gate):
    return gate.split("+")


CI_KMAX = 8                                               # longest cue suffix the ci gate measures
_SURP = {"s": None}                                       # ci gate: per-position surprisal [B, T] of the current sequence


def _ci(gate): return any(p.startswith("ci") for p in _parts(gate))


def _ctx_info(ids):
    """i[:, t] = log((t + 1) / c_t), c_t = occurrences of x_t in x_0..x_t: how rare a token is in the text read so far. Causal, and independent of the model."""
    B, T = ids.shape; out = torch.empty(B, T, device=ids.device); pos = torch.arange(T, device=ids.device)
    for b in range(B):
        o = torch.argsort(ids[b], stable=True); x = ids[b][o]                    # equal tokens are adjacent, in text order
        first = torch.cat([x.new_ones(1, dtype=torch.bool), x[1:] != x[:-1]]); start = torch.cummax(torch.where(first, pos, torch.zeros_like(pos)), 0).values
        rank = torch.empty_like(pos); rank[o] = pos - start + 1; out[b] = torch.log((pos + 1).float() / rank.float())
    return out


NG_K, NG_V = 5, 1 << 17                                   # n-gram information: longest context, size of the uniform base distribution


def _ng_info(ids):
    """i[:, t] = -log p(x_t | x_<t) under an n-gram model learned online from this text alone: p_k = (count(c_k x_t) + p_{k-1}) / (count(c_k) + 1) for the
    contexts c_k of the last k = 0..NG_K tokens, p_{-1} = 1 / NG_V. How predictable a token is from the text read so far. Causal, and independent of the model."""
    import collections, math
    out = torch.empty(ids.shape, device=ids.device)
    for b, x in enumerate(ids.tolist()):
        cc, cx, o = collections.Counter(), collections.Counter(), []
        for t, y in enumerate(x):
            p = 1 / NG_V; cs = [tuple(x[t - k:t]) for k in range(min(NG_K, t) + 1)]
            for c in cs: p = (cx[c, y] + p) / (cc[c] + 1)
            o.append(-math.log(p))
            for c in cs: cc[c] += 1; cx[c, y] += 1
        out[b] = torch.tensor(o)
    return out


@torch.no_grad()
def own_turn_surprisal(model, ids, S, own):
    """Gate part at: S with the surprisal of the study tokens ids[n0:n1] replaced by what the SAME unmodified model gives them when it reads them in its own turn, i.e. after
    the token ids `head` (an empty user turn and the opened reply of the chat template). own = (head, n0, n1). One more plain pass, no cache; causal in the study tokens.
    The first study token keeps its value (its context differs)."""
    head, n0, n1 = own; n1 = min(n1, ids.shape[1]); assert 0 <= n0 < n1
    x = torch.cat([torch.tensor([head], device=ids.device, dtype=ids.dtype).expand(ids.shape[0], -1), ids[:, n0:n1]], 1)
    h = model.model(input_ids=x, attention_mask=torch.ones_like(x) if model.config._attn_implementation != "rif_fast" else None, use_cache=False).last_hidden_state.to(ids.device)
    S = S.clone(); S[:, n0 + 1:n1] = _surprisal(h, x, _lmh(model))[:, len(head) + 1:].to(S.dtype); return S


def own_spec(tok, templated, text, ids, nin, **kw):
    """(head, n0, n1) for own_turn_surprisal: text = the user message inside the templated prompt, nin = end of the study phase, kw = template arguments."""
    c0 = templated.index(text[:60]); enc = tok(templated, add_special_tokens=False, return_offsets_mapping=True); assert enc["input_ids"][:ids.shape[1]] == ids[0].tolist()[:len(enc["input_ids"])]
    n0 = next(i for i, (b, e) in enumerate(enc["offset_mapping"]) if b >= c0 and e > b)
    return tok(tok.apply_chat_template([{"role": "user", "content": ""}], add_generation_prompt=True, tokenize=False, **kw), add_special_tokens=False)["input_ids"], n0, nin


def _info(S, ids, gate):
    """Information of each token for the ci gate. Default: the surprisal S of the unmodified model. cx: rarity in the context (_ctx_info); ng: n-gram information
    (_ng_info); cn, nm: the smaller of S and cx, of S and ng (a token counts as informative only if neither the model nor the text itself predicts it)."""
    P = [p for p in _parts(gate) if p in ("cx", "cn", "ng", "nm")]
    if not P: return S
    assert len(P) == 1, gate; x = ids[:, :S.shape[1]]; c = (_ctx_info(x) if P[0] in ("cx", "cn") else _ng_info(x)).to(S.dtype)
    return c if P[0] in ("cx", "ng") else torch.minimum(S, c)


@torch.no_grad()
def _surprisal(h, ids, lm_head, C=512):
    """s[:, t] = -log p_model(x_t | x_<t) from final hidden states h (s[:, 0] = 0)."""
    B, T = ids.shape; s = torch.zeros(B, T, device=ids.device)
    for t0 in range(0, T - 1, C):
        t1 = min(T - 1, t0 + C)
        lp = torch.log_softmax(lm_head(h[:, t0:t1]).float(), -1)
        s[:, t0 + 1:t1 + 1] = -torch.gather(lp, 2, ids[:, t0 + 1:t1 + 1, None])[..., 0]
    return s


def _gfac(r0, r1, pos0, allids, L, h, lm_head, gate, known_next, dtype):
    """Gate factor g [B, r1-r0, L] for rows pos0+r0 .. pos0+r1-1 (absolute). Parts (joined by '+'):
    pe: 1[x_{s+1} != x_j]; pred: p_model(x_j | x_<=s) * 1[x_{s+1} != x_j]; cueM: 1[x_{s-k} == x_{j-1-k}, k < M]
    (the retrieved item's preceding M tokens equal the current M tokens: same cue). Next-token parts are skipped when
    known_next is False (pending row; resolved later)."""
    B = allids.shape[0]; dev = allids.device; keys = allids[:, :L]
    rows = torch.arange(pos0 + r0, pos0 + r1, device=dev)
    g = torch.ones(B, r1 - r0, L, device=dev, dtype=dtype)
    for part in _parts(gate):
        if part in ("pe", "pred") and known_next:
            g *= (allids[:, rows + 1][:, :, None] != keys[:, None, :]).to(dtype)
        if part == "pred":
            p = torch.softmax(lm_head(h[:, r0:r1]).float(), -1)
            g *= torch.gather(p, 2, keys[:, None, :].expand(-1, r1 - r0, -1)).to(dtype)
        if part.startswith("cue"):
            j = torch.arange(L, device=dev)
            for k in range(int(part[3:])):
                cur = torch.where(rows - k >= 0, allids[:, (rows - k).clamp(min=0)], torch.full_like(allids[:, rows], -1))
                kp = torch.where(j - 1 - k >= 0, allids[:, (j - 1 - k).clamp(min=0)], torch.full_like(keys, -2))
                g *= (cur[:, :, None] == kp[:, None, :]).to(dtype)
        if part.startswith("cw"):                        # cue window cwMdD: j lies within D tokens after an earlier
            M, D = (int(v) for v in part[2:].split("d"))  # occurrence of the M-gram ending at s:
            j = torch.arange(L, device=dev); hit = torch.zeros(B, r1 - r0, L, device=dev, dtype=torch.bool)
            for d in range(D):                            # OR_{d<D} AND_{k<M} x_{s-k} == x_{j-1-d-k}
                al = torch.ones_like(hit)
                for k in range(M):
                    cur = torch.where(rows - k >= 0, allids[:, (rows - k).clamp(min=0)], torch.full_like(allids[:, rows], -1))
                    kp = torch.where(j - 1 - d - k >= 0, allids[:, (j - 1 - d - k).clamp(min=0)], torch.full_like(keys, -2))
                    al &= cur[:, :, None] == kp[:, None, :]
                hit |= al
            g *= hit.to(dtype)
        if part.startswith("ac"):                        # aligned cue acMdD: for some d < D the M-gram ending at s-d equals
            M, D = (int(v) for v in part[2:].split("d"))  # the M-gram ending at j-1-d, i.e. s and j sit at the same offset
            j = torch.arange(L, device=dev); hit = torch.zeros(B, r1 - r0, L, device=dev, dtype=torch.bool)
            for d in range(D):                            # d inside the continuations of two occurrences of one cue.
                al = torch.ones_like(hit)                 # With pe: the old continuation token x_j is inhibited only where
                for k in range(M):                        # the current continuation x_{s+1} contradicts it (a competitor).
                    cur = torch.where(rows - d - k >= 0, allids[:, (rows - d - k).clamp(min=0)], torch.full_like(allids[:, rows], -1))
                    kp = torch.where(j - 1 - d - k >= 0, allids[:, (j - 1 - d - k).clamp(min=0)], torch.full_like(keys, -2))
                    al &= cur[:, :, None] == kp[:, None, :]
                hit |= al
            g *= hit.to(dtype)
        if part.startswith("ci"):                        # cue information ciXdD: j lies within D tokens after an earlier
            X, D = part[2:].split("d"); th = int(X) / 10.0; D = int(D)   # occurrence e of the context ending at s, and the
            j = torch.arange(L, device=dev); hit = torch.zeros(B, r1 - r0, L, device=dev, dtype=torch.bool)  # matched suffix
            S = _SURP["s"]; assert S is not None, "ci gate needs _SURP (set by GPrefix / gated_trace)"   # (<= CI_KMAX tokens)
            PS = _parts(gate); ne = "ne" in PS and known_next  # ne: only if x_{s+1} != x_{e+1} (a new episode, not a re-mention)
            tau = [int(q[2:]) / 1000.0 for q in PS if q.startswith("cp")]   # cpN: only if p_model(x_{e+1} | x_<=s) >= N/1000
            prob = torch.softmax(lm_head(h[:, r0:r1]).float(), -1) if tau else None   # (the old continuation is an active
            sv = [int(q[2:]) / 10.0 for q in PS if q.startswith("sv")]      # svN: only if surprisal(x_j) >= N/10 nats (j is
            if sv:                                                          # episodic content, not a predictable template)
                Sj = torch.zeros(B, L, device=dev); n_ = min(L, S.shape[1]); Sj[:, :n_] = S[:, :n_]
                vic = (Sj >= sv[0])[:, None, :]
            for d in range(D):                            # carries >= X/10 nats: sum_k<l surprisal(x_{s-k}) under the model
                al = torch.ones_like(hit); info = torch.zeros(B, r1 - r0, L, device=dev)
                for k in range(CI_KMAX):
                    pk = rows - k
                    cur = torch.where(pk >= 0, allids[:, pk.clamp(min=0)], torch.full_like(allids[:, rows], -1))
                    kp = torch.where(j - 1 - d - k >= 0, allids[:, (j - 1 - d - k).clamp(min=0)], torch.full_like(keys, -2))
                    al &= cur[:, :, None] == kp[:, None, :]
                    sk = torch.where((pk >= 0) & (pk < S.shape[1]), S[:, pk.clamp(0, S.shape[1] - 1)], torch.zeros_like(S[:, :1]).expand(-1, len(rows)))
                    info += al.float() * sk[:, :, None]
                ok = info >= th; xe1 = allids[:, (j - d).clamp(min=0)]          # x_{e+1}, e = j-1-d   (competitor))
                if ne: ok &= allids[:, rows + 1][:, :, None] != xe1[:, None, :]
                if tau: ok &= torch.gather(prob, 2, xe1[:, None, :].expand(-1, r1 - r0, -1)) >= tau[0]
                if sv: ok &= vic
                hit |= ok
            g *= hit.to(dtype)
    for part in _parts(gate):                             # sink handling, applied after the other parts:
        if part.startswith("csk"):                        # cskN: row s inhibits the sinks (j < N) iff its gate fired on a
            N = int(part[3:])                             # non-sink position (cue-conditioned sink co-inhibition)
            past = torch.arange(N, L, device=dev)[None, :] <= rows[:, None]     # causal: only j <= s count
            g[:, :, :N] = ((g[:, :, N:] > 0) & past[None]).any(-1, keepdim=True).to(dtype)
        elif part.startswith("sk"):                       # skN: sinks keep their full, ungated trace
            g[:, :, :int(part[2:])] = 1
    if "pc" in _parts(gate):                              # cue-level prediction gate (row weight, sinks included)
        prob = torch.softmax(lm_head(h[:, r0:r1]).float(), -1)
        g *= _cue_weight(rows, allids, prob, _pc_M(gate), L).to(dtype)[:, :, None]
    return g


def _rt(gate):
    """rtN (control, P28/PREREG V): random targets with seed N. None if absent."""
    v = [int(p[2:]) for p in _parts(gate) if p.startswith("rt") and p[2:].isdigit()]
    return v[0] if v else None


def _keep_sinks(gate):
    v = [int(p[3:]) for p in _parts(gate) if p.startswith("csk")] or [int(p[2:]) for p in _parts(gate) if p.startswith("sk")]
    return v[0] if v else 0


@torch.no_grad()
def _rand_targets(C, pos0, seed, keep):
    """Random-target control, in place: for every row of C [B, R, L] (absolute position pos0 + i) that carries gated trace,
    permute its mass over the non-sink columns keep..row (a fixed pseudo-random permutation per (seed, row)). Rows, total
    mass per row and the sink columns are unchanged; only *which* earlier tokens are inhibited becomes random."""
    for i in range(C.shape[1]):
        r = pos0 + i; n = min(r + 1, C.shape[-1]) - keep
        if n <= 1: continue
        seg = C[:, i, keep:keep + n]
        if not bool(seg.any()): continue
        g = torch.Generator().manual_seed(seed * 1000003 + r)
        C[:, i, keep:keep + n] = seg[:, torch.randperm(n, generator=g).to(C.device)]


def _gate_rows(acc, pos0, allids, h, lm_head, gate, C=256):
    """In place: acc[:, i, :L] *= g for rows i (absolute position pos0 + i); allids holds x_{s+1} for every row."""
    L = acc.shape[-1]
    cnt = "cnt" in _parts(gate)                          # review control cnt: every gated pair adds 1 (no attention weight)
    for r0 in range(0, acc.shape[1], C):
        r1 = min(acc.shape[1], r0 + C)
        g = _gfac(r0, r1, pos0, allids, L, h, lm_head, gate, True, acc.dtype)
        if cnt:                                           # causal (j <= s), and only rows that carry trace (rows < nin)
            cz = torch.arange(L, device=acc.device)[None, :] <= torch.arange(pos0 + r0, pos0 + r1, device=acc.device)[:, None]
            acc[:, r0:r1, :L] = g * cz.to(acc.dtype)[None] * (acc[:, r0:r1, :L].sum(-1, keepdim=True) > 0).to(acc.dtype)
        else: acc[:, r0:r1, :L] *= g


def _pend_row(acc_row, pos, allids, h_row, lm_head, gate):
    """Row at absolute position pos whose next token is not known yet: kept raw, gated by _resolve once it is known."""
    return ("row", acc_row.clone(), pos, h_row.clone())


def _resolve(pend, allids, lm_head, gate):
    """Gated contribution of a pending row; allids now holds its next token. Exact for every gate (incl. pe + cskN)."""
    if pend[0] == "aw":                                   # ("aw", raw rows p0..pos, p0, hidden rows): placed row pos
        _, raw, p0, hr = pend; pos = p0 + raw.shape[1] - 1
        return _place_rows(raw, p0, pos, pos + 1, allids, gate, hraw=hr, lm_head=lm_head)[:, 0]
    _, acc_row, pos, h_row = pend; L = acc_row.shape[-1]
    g = _gfac(0, 1, pos, allids, L, h_row[:, None], lm_head, gate, True, acc_row.dtype)[:, 0]
    if "cnt" in _parts(gate):                            # causal (j <= pos), and only if the row carries trace
        cz = (torch.arange(L, device=acc_row.device) <= pos).to(acc_row.dtype)[None]
        return g * cz * (acc_row.sum(-1, keepdim=True) > 0).to(acc_row.dtype)
    return acc_row * g


def _nextdep(gate):
    return any(p in ("pe", "pred", "ne") for p in _parts(gate))


# ---------------------------------------------------------------------------------------------------------------------
# Aligned-window conflict gate awMdD (competitor-specific inhibition). Row s that ends an M-gram cue retrieves (attends to)
# j, which sits d tokens after an earlier occurrence of the cue (smallest such d). The old continuation token x_j is
# inhibited only if the CURRENT continuation contradicts it at the same offset: x_{s+1+d} != x_j. An update ("cue A ...
# cue B") is inhibited; a consistent re-mention ("cue A ... cue A") is not. Because x_{s+1+d} is known only d+1 tokens
# later, the contribution abar[s, j] is *placed* at row r = s + d: placed row r depends on x_{r+1} only, exactly like pe,
# so the trace is causal and the pending-row machinery is unchanged. cskN: raw row s adds its attention to the sinks
# (j < N) once, at the first d where it fired on a non-sink j <= s. Requires frz (only input rows add trace).
def _cue_weight(srow, x, prob, M, L):
    """pc (cue-level prediction gate): w_s = max over earlier occurrences e < s of the M-gram ending at s (continuation
    j = e+1 <= s) of p_model(x_j | x_<=s), the unmodified model's probability, at s, of that old continuation. prob:
    [B, R, V] for rows srow. Returns [B, R] (0 where the cue never occurred before)."""
    B, R = prob.shape[:2]; dev = prob.device; j = torch.arange(L, device=dev)
    al = (j[None, :] <= srow[:, None])[None].expand(B, -1, -1).clone() & (srow >= 0)[None, :, None]
    for k in range(M):
        cur = torch.where(srow - k >= 0, x[:, (srow - k).clamp(min=0)], torch.full_like(x[:, :1].expand(-1, R), -1))
        kp = torch.where(j - 1 - k >= 0, x[:, (j - 1 - k).clamp(min=0)], torch.full_like(x[:, :L], -2))
        al &= cur[:, :, None] == kp[:, None, :]
    pj = torch.gather(prob, 2, x[:, :L][:, None, :].expand(-1, R, -1))
    return (pj * al.to(pj.dtype)).amax(-1)


def _pc_M(gate):
    """Cue length used by pc: the M of the cwMdD / awMdD part."""
    for p in _parts(gate):
        if p.startswith(("cw", "aw")): return int(p[2:].split("d")[0])
    raise AssertionError("pc needs cwMdD or awMdD")


def F_pad(x, L):
    """Pad the last dim of x with zeros to length L."""
    return torch.cat([x, x.new_zeros(*x.shape[:-1], L - x.shape[-1])], -1) if x.shape[-1] < L else x


def _aw(gate):
    for p in _parts(gate):
        if p.startswith("aw"):
            M, D = (int(v) for v in p[2:].split("d")); return M, D
    return None


def _place_rows(raw, p0, r0, r1, allids, gate, C=128, hraw=None, lm_head=None):
    """Placed rows r0..r1-1 (absolute) of the awMdD trace. raw[:, i] = raw abar row of absolute position p0 + i (rows
    max(0, r0-D+1) .. r1-1 must be present); allids must hold x_{r1}. Returns [B, r1-r0, L], L = raw.shape[-1].
    Part pw (prediction-weighted; needs hraw = unmodified hidden states indexed like raw, and lm_head): the contribution of
    raw row s to j (offset d) is scaled by p_model(x_{j-d} | x_<=s), the probability the unmodified model gave, at the cue
    end s, to the first token of that old continuation; the sink part of row s is scaled by the largest such weight
    among the positions it fired on at that d."""
    M, D = _aw(gate); N = ([int(p[3:]) for p in _parts(gate) if p.startswith("csk")] or [0])[0]
    pw = "pw" in _parts(gate); pc = "pc" in _parts(gate); assert not (pw or pc) or hraw is not None
    B, _, L = raw.shape; dev = raw.device; x = allids; xj = x[:, :L][:, None, :]; j = torch.arange(L, device=dev)
    out = torch.zeros(B, r1 - r0, L, device=dev, dtype=raw.dtype)

    def tok(pos, fill):
        return torch.where(pos >= 0, x[:, pos.clamp(min=0)], torch.full_like(x[:, :1].expand(-1, pos.shape[-1]), fill))

    def hit(srow, dd):                                    # AND_k x_{s-k} == x_{j-1-dd-k}
        al = torch.ones(B, srow.shape[0], L, device=dev, dtype=torch.bool)
        for k in range(M):
            jk = j - 1 - dd - k
            kp = torch.where(jk >= 0, x[:, jk.clamp(min=0)], torch.full_like(x[:, :L], -2))
            al &= tok(srow - k, -1)[:, :, None] == kp[:, None, :]
        return al & (srow >= 0)[None, :, None]

    for c0 in range(r0, r1, C):
        c1 = min(r1, c0 + C); rows = torch.arange(c0, c1, device=dev); R = c1 - c0
        if pw or pc:                                      # probabilities of raw rows c0-D+1 .. c1-1 (unmodified model)
            q0 = max(c0 - D + 1, 0, p0)
            prob = torch.softmax(lm_head(hraw[:, q0 - p0:c1 - p0]).float(), -1)
            if pc: wq = _cue_weight(torch.arange(q0, c1, device=dev), x, prob, M, L).to(raw.dtype)   # rows q0..c1-1
        for d in range(D):
            srow = rows - d
            if (srow < 0).all(): continue
            if pw:
                first = x[:, (j - d).clamp(min=0)]                                    # x_{j-d}: first old token
                pr = prob[:, (srow - q0).clamp(min=0)]                                 # [B, R, V]
                W = torch.gather(pr, 2, first[:, None, :].expand(-1, R, -1)).to(raw.dtype)   # [B, R, L]
            H = [hit(srow, dd) for dd in range(d + 1)]
            seen = torch.zeros_like(H[0]); fb = torch.zeros(B, R, device=dev, dtype=torch.bool)
            for dd in range(d + 1):
                mn = H[dd] & ~seen; seen |= H[dd]
                g = mn & (tok(srow + 1 + dd, -3)[:, :, None] != xj)             # x_{s+1+dd} != x_j
                if N:
                    fm = g[:, :, N:] & (j[N:][None, :] <= srow[:, None])[None]; f = fm.any(-1)
                    if dd < d: fb |= f; continue
                    sk = f & ~fb; gw = g.to(raw.dtype)
                    if pw:
                        gw = gw * W; skw = (W[:, :, N:] * fm.to(raw.dtype)).amax(-1) * sk.to(raw.dtype)
                    else: skw = sk.to(raw.dtype)
                    gw[:, :, :N] = skw[:, :, None]
                elif dd < d: continue
                else: gw = g.to(raw.dtype) * (W if pw else 1)
                rr = raw[:, (srow - p0).clamp(min=0)] * (srow >= 0)[None, :, None].to(raw.dtype)
                if pc: rr = rr * wq[:, (srow - q0).clamp(min=0)][:, :, None]
                out[:, c0 - r0:c1 - r0] += rr * gw
    return out


class GPrefix(Prefix):
    """Prefix decoding under gated RII (arm: src, beta, dst, gate: parts pe | pred | cueM joined by '+'). Exact against
    gated two-pass recomputation of the whole sequence (tests/test_rif.py::test_gprefix_matches_recompute)."""

    @torch.no_grad()
    def __init__(self, model, ids, arm):
        from transformers import DynamicCache
        self.m, self.arm, self.T0, self.ids = model, dict(arm), ids.shape[1], ids
        self.rii, self.gate = True, arm["gate"]
        cap = [float(p[3:]) for p in _parts(self.gate) if p.startswith("cap")]
        nsk = [int(p.lstrip("cs").lstrip("k")) for p in _parts(self.gate) if p.startswith(("sk", "csk"))]
        self.cap = (nsk[0], cap[0]) if cap else None                 # capX: sink bias <= X logits (needs skN or cskN)
        assert not cap or nsk, "capX needs skN or cskN"
        src = arm["src"]; self.nsrc = sum(len(v) for v in src.values()); B, T = ids.shape
        self.cc, self.ca = new_cache(model), new_cache(model)
        reset(mode="collect", src=src, acc=torch.zeros(B, T, T, device=ids.device))
        h = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=self.cc, use_cache=True).last_hidden_state.to(ids.device)
        C = REG["acc"]; reset(); C.div_(self.nsrc)
        self.nin = arm.get("nin")                                          # study phase only: raw rows >= nin add nothing
        PS_ = _parts(self.gate); assert not ("ao" in PS_ and "co" in PS_)
        assert self.nin is not None or not ("ao" in PS_ or "co" in PS_), "ao / co need nin"
        self.rowlim = (self.nin, 1 << 40) if "ao" in PS_ else (0, self.nin) if "co" in PS_ else None   # review controls
        if self.nin is not None: C[:, self.nin:] = 0
        self.surp = None
        if _ci(self.gate):                                                 # ci gate: surprisal of the prefix tokens; exact
            assert self.nin is not None, "ci gate is study-phase only (needs nin)"    # because rows >= nin add nothing
            self.surp = _surprisal(h, ids, _lmh(model))
            if "at" in _parts(self.gate): assert self.nin <= T, "at: the study phase must lie in the prefix"; self.surp = own_turn_surprisal(model, ids, self.surp, arm["own"])
            self.surp = _info(self.surp, ids, self.gate); _SURP["s"] = self.surp; self.hlast = h[:, -1:].clone()
        if _aw(self.gate):
            assert "frz" in _parts(self.gate), "awMdD requires frz"
            D = _aw(self.gate)[1]; pw = "pw" in _parts(self.gate) or "pc" in _parts(self.gate)
            raw = torch.cat([C.new_zeros(B, max(0, D - T), T), C[:, max(0, T - D):]], 1).clone()
            hr = torch.cat([h.new_zeros(B, max(0, D - T), h.shape[-1]), h[:, max(0, T - D):]], 1).clone() if pw else None
            self.pend = ("aw", raw, T - D, hr)                                 # placed row T-1 waits for x_T
            Pl = torch.zeros_like(C)
            for r0 in range(0, T - 1, 512):
                Pl[:, r0:min(T - 1, r0 + 512)] = _place_rows(C, 0, r0, min(T - 1, r0 + 512), ids, self.gate,
                                                             hraw=h if pw else None, lm_head=_lmh(model))
            del C, h; C = Pl
        else:
            self.pend = _pend_row(C[:, T - 1], T - 1, ids, h[:, T - 1], _lmh(model), self.gate); C[:, T - 1] = 0
            _gate_rows(C[:, :T - 1], 0, ids, h, _lmh(model), self.gate); del h
            if _rt(self.gate) is not None: _rand_targets(C[:, :T - 1], 0, _rt(self.gate), _keep_sinks(self.gate))
        assert _rt(self.gate) is None or not _aw(self.gate), "rtN is implemented for the non-aw gates only"
        torch.cumsum(C, 1, out=C); self.Ifin = C[:, -1].clone()
        reset(mode="apply", beta=arm["beta"], dst=arm.get("dst"), I=C, Iincl=True, Ifin=self.Ifin, sinkcap=self.cap, rowlim=self.rowlim)
        model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=self.ca, use_cache=True, logits_to_keep=1)
        reset(); del C; mark(self.cc); mark(self.ca)

    def _gcollect(self, x, L):
        B, S = x.shape
        reset(mode="collect", src=self.arm["src"], acc=torch.zeros(B, S, L, device=x.device), rel=True)
        h = self.m.model(input_ids=x, attention_mask=torch.ones(B, L, dtype=torch.long, device=x.device),
                         past_key_values=self.cc, use_cache=True).last_hidden_state.to(x.device)
        acc = REG["acc"]; reset(); return acc / self.nsrc, h

    @torch.no_grad()
    def answer(self, suf, max_new, stop, logits_only=False):
        """As Prefix.answer; logits_only=True returns the suffix logits [B, S, V] under gated RII and decodes nothing."""
        m, dev, lm = self.m, suf.device, _lmh(self.m); B, S = suf.shape; L = self.T0 + S; out = []
        allids = torch.cat([self.ids, suf], 1)
        if self.surp is not None: _SURP["s"] = self.surp                               # (rows < T0: the prefix only)
        frz = "frz" in _parts(self.gate)   # frz: generated rows never add trace
        pr = _resolve(self.pend, allids, lm, self.gate)                                # row T0-1, followed by suf[0]
        if _rt(self.gate) is not None: pr = pr[:, None].clone(); _rand_targets(pr, self.T0 - 1, _rt(self.gate), _keep_sinks(self.gate)); pr = pr[:, 0]
        Ifin0 = self.Ifin + pr
        Rr, h = self._gcollect(suf, L)                                                 # rows T0 .. T0+S-1
        if self.nin is not None: Rr[:, max(0, self.nin - self.T0):] = 0
        if self.surp is not None:                                                      # ci: surprisal of the suffix tokens
            assert self.nin <= L, "ci gate: nin must lie within prefix + suffix"
            lp = torch.log_softmax(lm(torch.cat([self.hlast, h[:, :-1]], 1)).float(), -1)
            _SURP["s"] = _info(torch.cat([self.surp, -torch.gather(lp, 2, suf[:, :, None])[..., 0]], 1), allids, self.gate)
        if _aw(self.gate):
            D = _aw(self.gate)[1]; raw = torch.cat([F_pad(self.pend[1], L), Rr], 1); p0 = self.T0 - D
            hc = torch.cat([self.pend[3], h], 1) if self.pend[3] is not None else None
            pend = ("aw", raw[:, -D:].clone(), L - D, hc[:, -D:].clone() if hc is not None else None)
            Rr = torch.zeros_like(Rr)
            if S > 1: Rr[:, :S - 1] = _place_rows(raw, p0, self.T0, L - 1, allids, self.gate, hraw=hc, lm_head=lm)
        else:
            pend = _pend_row(Rr[:, S - 1], L - 1, allids, h[:, S - 1], lm, self.gate); Rr[:, S - 1] = 0
            if S > 1: _gate_rows(Rr[:, :S - 1], self.T0, allids, h, lm, self.gate)
        Ipad = torch.cat([Ifin0, Ifin0.new_zeros(B, S)], 1)
        cum = Rr.cumsum(1); Isuf = Ipad[:, None] + torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1)
        Ifin = Ipad + cum[:, -1]
        reset(mode="apply", beta=self.arm["beta"], dst=self.arm.get("dst"), I=Isuf, Ioff=self.T0, Ifin=Ifin, sinkcap=self.cap, rowlim=self.rowlim)
        o = m(input_ids=suf, attention_mask=torch.ones(B, L, dtype=torch.long, device=dev), past_key_values=self.ca, use_cache=True)
        if logits_only: crop(self.cc, self.T0); crop(self.ca, self.T0); reset(); return o.logits
        nxt = pick(o.logits[:, -1]).to(dev)
        for _ in range(max_new):
            t = int(nxt)
            if t in stop: break
            out.append(t)
            allids = torch.cat([allids, nxt], 1); L += 1
            if pend is not None:
                Ifin = Ifin + _resolve(pend, allids, lm, self.gate)                   # row L-2 is followed by t
            if frz or self.nin is not None: pend = None                                # input rows only (see gated_trace)
            elif _aw(self.gate): raise AssertionError("awMdD requires frz")
            else:
                row, hr = self._gcollect(nxt, L)
                pend = _pend_row(row[:, 0], L - 1, allids, hr[:, 0], lm, self.gate)
            Ifin = torch.cat([Ifin, Ifin.new_zeros(B, 1)], 1)
            reset(mode="apply", beta=self.arm["beta"], dst=self.arm.get("dst"), I=Ifin[:, None], Ioff=L - 1, Ifin=Ifin, sinkcap=self.cap, rowlim=self.rowlim)
            o = m(input_ids=nxt, attention_mask=torch.ones(1, L, dtype=torch.long, device=dev), past_key_values=self.ca, use_cache=True)
            nxt = pick(o.logits[:, -1]).to(dev)
        crop(self.cc, self.T0); crop(self.ca, self.T0); reset(); return out


@torch.no_grad()
def gated_trace(model, ids, src, gate, n_in=None, nin=None, own=None):
    """Reference: gated trace of a complete sequence by full recomputation. I [B,T,T] exclusive, Ifin [B,T] (rows
    0..T-2; the last row has no next token yet). n_in: rows >= n_in (generated tokens) add no trace (gate part frz)."""
    B, T = ids.shape; nsrc = sum(len(v) for v in src.values())
    reset(mode="collect", src=src, acc=torch.zeros(B, T, T, device=ids.device))
    h = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state.to(ids.device)
    acc = REG["acc"]; reset(); acc.div_(nsrc); acc[:, T - 1] = 0
    if nin is not None: acc[:, nin:] = 0                  # study phase only (GPrefix arm "nin"): raw rows >= nin add nothing
    if _ci(gate):
        assert nin is not None; S = _surprisal(h, ids, _lmh(model))
        if "at" in _parts(gate): S = own_turn_surprisal(model, ids, S, own)
        _SURP["s"] = _info(S, ids, gate)[:, :nin]
    if _aw(gate):
        Pl = torch.zeros_like(acc); Pl[:, :T - 1] = _place_rows(acc, 0, 0, T - 1, ids, gate, hraw=h, lm_head=_lmh(model)); acc = Pl
    else: _gate_rows(acc[:, :T - 1], 0, ids, h, _lmh(model), gate)
    if n_in is not None: acc[:, n_in:] = 0
    cum = acc.cumsum(1); return torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1), cum[:, -1]


def query_start(tok, templated, marker, ids):
    """Token index of the first token of the query (the last occurrence of marker in the templated prompt): the GPrefix
    arm nin for study-phase-only inhibition. Asserts that re-tokenising the templated text reproduces ids exactly."""
    ci = templated.rfind(marker); assert ci >= 0, marker
    enc = tok(templated, add_special_tokens=False, return_offsets_mapping=True)
    assert enc["input_ids"] == ids[0].tolist(), "templated text does not re-tokenise to ids"
    return next(i for i, (_, e) in enumerate(enc["offset_mapping"]) if e > ci)

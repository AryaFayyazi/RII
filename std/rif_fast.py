"""Fast, memory-light RII for the method of record (gate ciXdD+frz[+cskN], study phase nin, any dst).

Equivalent to rif.GPrefix (tests/test_rif.py::test_fast_matches_reference), but:
  * every head runs stock SDPA in the model dtype (base = deployment attention); only the source heads are recomputed in fp32
    with the inhibition bias during pass 2;
  * the cue gate depends only on tokens and the unmodified model's surprisal, so it is computed first as a SPARSE event list
    (s, j); the source heads' attention is evaluated only at those events from stored q, k and per-row log-normalisers
    (no T x T trace and no T x T mask: memory O(T * T / chunk + events) instead of O(T^2));
  * the bias for a block of query rows is rebuilt from per-block checkpoints of the cumulative trace.
Scope: dense causal decoders without sliding windows or attention soft-capping (Qwen2/Qwen3/Llama/Mistral); batch 1, no padding.
Attention implementation name: "rif_fast" (mask interface returns None for causal; causality is applied here)."""
import torch
import torch.nn.functional as F
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask
from std import rif as R

FAST = dict(mode="off",   # off | collect | apply
            src=None,     # {layer: [heads]}
            store={},     # collect: layer -> (q [h,T,d] fp32 (unscaled), k [h,T,d] fp32, lse [h,T]), scaling
            beta=0.0, bias=None, chunk=1024)


def freset(**kw):
    FAST.update(mode="off", src=None, dst="src", store={}, beta=0.0, bias=None); FAST.update(kw)


def _causal(Q, L, dev):
    off = L - Q
    return torch.arange(L, device=dev)[None, :] <= (torch.arange(Q, device=dev)[:, None] + off)


def fast_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    assert attention_mask is None, "rif_fast: causal, unpadded batches only"
    assert getattr(module, "sliding_window", None) is None, "rif_fast: no sliding-window layers"
    assert not torch.is_tensor(getattr(module, "sinks", None)), "rif_fast: no learned attention sinks (gpt-oss)"
    li = module.layer_idx; B, H, Q, D = query.shape; G, L = key.shape[1], key.shape[2]; r = H // G; dev = query.device
    assert B == 1
    if Q == L: out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling, enable_gqa=r > 1)
    elif Q == 1: out = F.scaled_dot_product_attention(query, key, value, scale=scaling, enable_gqa=r > 1)
    else: out = F.scaled_dot_product_attention(query, key, value, attn_mask=_causal(Q, L, dev), scale=scaling, enable_gqa=r > 1)
    hs = (FAST["src"] or {}).get(li)
    if FAST["mode"] == "apply" and FAST["dst"] != "src": hs = list(range(H)) if FAST["dst"] is None else FAST["dst"].get(li)      # where inhibition acts
    if hs and FAST["mode"] == "collect":
        assert Q == L, "collect: one full pass over the prefix"
        q = query[0, hs].float(); k = key[0, [h // r for h in hs]].float(); C = FAST["chunk"]
        lse = torch.empty(len(hs), Q, device=dev)
        for c0 in range(0, Q, C):
            c1 = min(Q, c0 + C)
            s = torch.matmul(q[:, c0:c1], k[:, :c1].transpose(1, 2)) * scaling
            s = s.masked_fill(~_causal(c1 - c0, c1, dev)[None], float("-inf"))
            lse[:, c0:c1] = torch.logsumexp(s, -1)
        FAST["store"][li] = (q, k, lse, scaling)
    if hs and FAST["mode"] == "apply" and FAST["beta"] != 0:
        q = query[0, hs].float(); k = key[0, [h // r for h in hs]].float(); v = value[0, [h // r for h in hs]].float()
        o = torch.empty(len(hs), Q, D, device=dev); C = FAST["chunk"]; off = L - Q; HG = 8                  # HG heads at a time (memory)
        for c0 in range(0, Q, C):
            c1 = min(Q, c0 + C)
            m = torch.arange(L, device=dev)[None, :] <= torch.arange(off + c0, off + c1, device=dev)[:, None]
            b = FAST["beta"] * FAST["bias"](off + c0, off + c1, L)[None]
            for h0 in range(0, len(hs), HG):
                s = torch.matmul(q[h0:h0 + HG, c0:c1], k[h0:h0 + HG].transpose(1, 2)) * scaling
                o[h0:h0 + HG, c0:c1] = torch.matmul(torch.softmax(s.masked_fill(~m[None], float("-inf")) - b, -1), v[h0:h0 + HG])
        out = out.clone(); out[0, hs] = o.to(out.dtype)
    return out.transpose(1, 2).contiguous(), None


AttentionInterface.register("rif_fast", fast_attention)
AttentionMaskInterface.register("rif_fast", flash_attention_mask)


def _gate_events(ids, S, nin, th, D, N, C=256):
    """Sparse ci gate, exactly rif._gfac's ciXdD (+cskN) for rows s < nin restricted to j <= s (causal; abar[s, j] = 0
    otherwise). ids [T] long, S [T] surprisal. Returns (s_idx, j_idx) long tensors."""
    T = ids.shape[0]; dev = ids.device; K = R.CI_KMAX
    Sp = torch.cat([S.new_zeros(K), S])                                  # Sp[s + K - k] = S[s - k] (0 for s - k < 0)
    maxinfo = torch.stack([Sp[K - k:K - k + T] for k in range(K)]).sum(0)
    rows_all = torch.nonzero((torch.arange(T, device=dev) < nin) & (maxinfo >= th)).squeeze(1)
    ev_s, ev_j = [], []
    for c in range(0, rows_all.numel(), C):
        rows = rows_all[c:c + C]; Lc = int(rows.max()) + 1; j = torch.arange(Lc, device=dev)
        hit = torch.zeros(rows.numel(), Lc, device=dev, dtype=torch.bool)
        for d in range(D):
            al = torch.ones_like(hit); info = torch.zeros(rows.numel(), Lc, device=dev)
            for k in range(K):
                pk = rows - k
                cur = torch.where(pk >= 0, ids[pk.clamp(min=0)], torch.full_like(rows, -1))
                jk = j - 1 - d - k
                kp = torch.where(jk >= 0, ids[jk.clamp(min=0)], torch.full_like(j, -2))
                al &= cur[:, None] == kp[None, :]
                sk = torch.where(pk >= 0, S[pk.clamp(min=0)], torch.zeros_like(S[:1]).expand(rows.numel()))
                info += al.float() * sk[:, None]
            hit |= info >= th
        hit &= j[None, :] <= rows[:, None]                               # causal
        if N:
            fired = hit[:, N:].any(-1) if Lc > N else torch.zeros(rows.numel(), dtype=torch.bool, device=dev)
            hit[:, :N] = fired[:, None] & (j[None, :N] <= rows[:, None])
        si, ji = torch.nonzero(hit, as_tuple=True)
        ev_s.append(rows[si]); ev_j.append(ji)
    if not ev_s: return torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, dtype=torch.long, device=dev)
    return torch.cat(ev_s), torch.cat(ev_j)


SE_W, SE_AMIN = 16, 0.005        # seX gate: targets are non-local (j <= s - SE_W) and attended with mean prob >= SE_AMIN


def _parse_gate(gate):
    """-> (ci (threshold, D) or None, se threshold or None, N). Supports [ciXdD][+seX]+frz[+cskN] (at least one of ci, se)."""
    P = R._parts(gate); ci = [p for p in P if p.startswith("ci")]; se = [p for p in P if p.startswith("se")]
    assert "frz" in P and len(ci) <= 1 and len(se) <= 1 and (ci or se), gate
    allowed = {"frz", "cx", "cn", "ng", "nm", "at"} | set(ci) | set(se) | {p for p in P if p.startswith("csk")}
    assert set(P) <= allowed, f"rif_fast supports [ciXdD][+cx|+cn|+ng|+nm][+at][+seX]+frz[+cskN] only: {gate}"
    N = [int(p[3:]) for p in P if p.startswith("csk")]
    c = None
    if ci: X, D = ci[0][2:].split("d"); c = (int(X) / 10.0, int(D))
    return c, (int(se[0][2:]) / 10.0 if se else None), (N[0] if N else 0)


def _se_events(S, nin, th, store, nsrc, N, C=256):
    """Prediction-error gate: rows s with s + 1 < nin and surprisal(x_{s+1}) >= th; targets N <= j <= s - SE_W with mean
    source-head attention abar[s, j] >= SE_AMIN (abar from the unmodified pass)."""
    dev = S.device; T = S.shape[0]
    rows_all = torch.nonzero((torch.arange(T, device=dev) + 1 < nin) & (torch.cat([S[1:], S.new_zeros(1)]) >= th)).squeeze(1)
    rows_all = rows_all[rows_all - SE_W >= N]
    ev_s, ev_j = [], []
    for c in range(0, rows_all.numel(), C):
        rows = rows_all[c:c + C]; Lc = int(rows.max()) + 1 - SE_W; ab = torch.zeros(rows.numel(), Lc, device=dev)
        for q, k, lse, sc in store.values():
            ab += torch.exp(torch.matmul(q[:, rows], k[:, :Lc].transpose(1, 2)) * sc - lse[:, rows, None]).sum(0)
        ab /= nsrc; j = torch.arange(Lc, device=dev)
        hit = (ab >= SE_AMIN) & (j[None, :] <= rows[:, None] - SE_W) & (j[None, :] >= N)
        si, ji = torch.nonzero(hit, as_tuple=True); ev_s.append(rows[si]); ev_j.append(ji)
    if not ev_s: return torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, dtype=torch.long, device=dev)
    return torch.cat(ev_s), torch.cat(ev_j)


def _union_csk(parts, T, N):
    """Union of (s, j) event lists without duplicates; cskN: rows with an event on a non-sink j get every sink j < N (j <= s),
    rows without one get no sink event (exactly rif._gfac's csk)."""
    dev = parts[0][0].device
    key = torch.unique(torch.cat([s * T + j for s, j in parts])) if parts else torch.zeros(0, dtype=torch.long, device=dev)
    es, ej = key // T, key % T
    if N:
        ns = ej >= N; es, ej = es[ns], ej[ns]
        fired = torch.unique(es)
        if fired.numel():
            js = torch.arange(N, device=dev); sel = js[None, :] <= fired[:, None]
            es = torch.cat([es, fired[:, None].expand(-1, N)[sel]]); ej = torch.cat([ej, js[None, :].expand(fired.numel(), -1)[sel]])
    return es, ej


class FastRII:
    """Drop-in for rif.GPrefix (arm keys: src, beta, gate, nin, dst) on a model loaded with
    attn_implementation="rif_fast". beta = 0 or arm None gives the base model (stock SDPA)."""

    @torch.no_grad()
    def __init__(self, model, ids, arm):
        from transformers import DynamicCache
        self.m, self.T0 = model, ids.shape[1]; self.arm = arm; dev = ids.device
        self.ca = DynamicCache(); R.reset(); freset()
        assert "linear_attention" not in (getattr(model.config.get_text_config(), "layer_types", None) or []), "rif_fast: attention-only models (use the reference path for hybrids)"
        if arm is None or arm.get("beta", 0) == 0:
            self.rii = False
            model(input_ids=ids, past_key_values=self.ca, use_cache=True, logits_to_keep=1); return
        self.dst = arm.get("dst", arm["src"])                             # absent: the trace heads; None: every head; or {layer: heads}
        self.rii = True; src = arm["src"]; nin = arm["nin"]; assert 0 < nin <= self.T0, "rif_fast needs 0 < nin <= T0 (the ci gate does not use the next token)"
        ci, se, N = _parse_gate(arm["gate"])
        freset(mode="collect", src=src)                                  # pass 1: stock attention + source-head q, k, lse
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state
        store = FAST["store"]; freset()
        S = R._surprisal(h, ids, R._lmh(model)); del h
        if "at" in R._parts(arm["gate"]): S = R.own_turn_surprisal(model, ids, S, arm["own"])       # (FAST mode is off here: a plain pass)
        S = R._info(S, ids, arm["gate"])[0]
        nsrc = sum(len(v) for v in src.values()); parts = []
        if ci: parts.append(_gate_events(ids[0], S, nin, ci[0], ci[1], 0))
        if se is not None: parts.append(_se_events(S, nin, se, store, nsrc, N))
        es, ej = _union_csk(parts, self.T0, N)
        eci = None                                                       # with se: which events survive without row s's next token
        if se is not None:
            ck_ = _union_csk(parts[:1], self.T0, N) if ci else None
            eci = torch.isin(es * self.T0 + ej, ck_[0] * self.T0 + ck_[1]) if ci else torch.zeros_like(es, dtype=torch.bool)
        w = torch.zeros(es.numel(), device=dev)
        for li, (q, k, lse, sc) in store.items():                         # abar at the events only
            for e0 in range(0, es.numel(), 1 << 20):
                s_, j_ = es[e0:e0 + (1 << 20)], ej[e0:e0 + (1 << 20)]
                w[e0:e0 + s_.numel()] += torch.exp((q[:, s_] * k[:, j_]).sum(-1) * sc - lse[:, s_]).sum(0)
        w /= nsrc; del store
        if R.REG.get("nosink") or R.REG.get("onlysink"): raise AssertionError("rif_fast: nosink/onlysink not supported")
        order = torch.argsort(es, stable=True); self.es, self.ej, self.w = es[order], ej[order], w[order]
        self.eci = None if eci is None else eci[order]
        C = FAST["chunk"]; nb = (self.T0 + C - 1) // C                    # checkpoints: I (exclusive) at rows 0, C, 2C, ...
        self.ck = torch.zeros(nb + 1, self.T0, device=dev)
        blk = torch.div(self.es, C, rounding_mode="floor")
        for b in range(nb):
            self.ck[b + 1] = self.ck[b]
            sel = blk == b
            if sel.any(): self.ck[b + 1].index_add_(0, self.ej[sel], self.w[sel])
        self.Ifin = self.ck[nb].clone()                                   # all study rows (rows >= nin carry no events)
        freset(mode="apply", src=src, dst=self.dst, beta=float(arm["beta"]), bias=self._bias)
        model(input_ids=ids, past_key_values=self.ca, use_cache=True, logits_to_keep=1)    # prefix logits are never used
        freset()

    def _bias(self, a, b, L):
        """Exclusive trace I[t, :L] for absolute rows a..b-1."""
        dev = self.ck.device; out = torch.zeros(b - a, L, device=dev); C = FAST["chunk"]
        if a >= self.T0: out[:, :self.T0] = self.Ifin; return out
        assert a % C == 0 and b <= self.T0, (a, b)
        bi = a // C; out[:, :self.T0] = self.ck[bi]
        sel = (self.es >= a) & (self.es < b - 1)                          # event row s affects rows t > s
        if sel.any():
            d = torch.zeros(b - a, self.T0, device=dev)
            d.index_put_((self.es[sel] - a + 1, self.ej[sel]), self.w[sel], accumulate=True)
            out[:, :self.T0] += d.cumsum(0)
        return out

    @torch.no_grad()
    def set_ctx(self, n):
        """Checkpoint: make the object equal to FastRII(model, ids[:, :n], arm with nin = n) (n <= the current length; call
        with decreasing n). Exact because every quantity is causal: the KV cache, surprisal, the gate events of rows s < n and
        the inhibited pass-2 rows < n do not depend on later tokens. The frozen trace becomes the exclusive trace at row n."""
        assert 0 < n <= self.T0, (n, self.T0)
        R.crop(self.ca, n)
        if self.rii:
            assert n <= self.arm["nin"], "checkpoints must lie inside the study phase"
            C = FAST["chunk"]; b = (n - 1) // C; I = self.ck[b].clone()   # ck[b]: events of rows s < b*C <= n-1
            keep = self.es < n                                           # se events of row n-1 used x_n: not in the prefix
            if self.eci is not None: keep &= (self.es < n - 1) | self.eci
            sel = keep & (self.es >= b * C)
            if sel.any(): I.index_add_(0, self.ej[sel], self.w[sel])
            self.Ifin = I[:n].clone()
            self.es, self.ej, self.w = self.es[keep], self.ej[keep], self.w[keep]
            if self.eci is not None: self.eci = self.eci[keep]
            self.ck = self.ck[:, :n]
        self.T0 = n

    @torch.no_grad()
    def answer(self, suf, max_new, stop, logits_only=False):
        m = self.m; dev = suf.device; out = []
        if self.rii: freset(mode="apply", src=self.arm["src"], dst=self.dst, beta=float(self.arm["beta"]), bias=self._bias)
        o = m(input_ids=suf, past_key_values=self.ca, use_cache=True)
        if logits_only: R.crop(self.ca, self.T0); freset(); return o.logits
        nxt = R.pick(o.logits[:, -1]).to(dev)
        for _ in range(max_new):
            t = int(nxt)
            if t in stop: break
            out.append(t)
            o = m(input_ids=nxt, past_key_values=self.ca, use_cache=True)
            nxt = R.pick(o.logits[:, -1]).to(dev)
        R.crop(self.ca, self.T0); freset(); return out

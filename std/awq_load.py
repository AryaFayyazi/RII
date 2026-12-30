"""Load an AutoAWQ (GEMM, 4-bit, group 128) checkpoint into a stock HF Llama or Qwen2 model (Qwen2: q/k/v biases kept in bf16) so the rif attention backend works on it.
Only the decoder Linear layers are quantized (AWQLinear); embeddings, norms and lm_head are the checkpoint's bf16/fp16 tensors.
Matmuls use vLLM's AWQ CUDA kernels (awq_dequantize + matmul for long inputs, awq_gemm for short ones), checked against the
pure-torch reference dequantization `dequant_ref` (validated on CPU against the bf16 Llama-3.3-70B weights: per-input-column
scaled residual 0.02-0.10 with the AWQ pack order vs 0.95-0.97 with a naive order). Layers are split over the visible GPUs.
Attention, RoPE and norms are untouched HF code, so rif's two-pass trace runs unchanged."""
import json, os
import torch, torch.nn as nn
from std import rif as _rif   # registers the "rif" attention backend
from safetensors import safe_open

AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def unpack_ref(x):
    out = torch.empty(x.shape[0], x.shape[1] * 8, dtype=torch.int32, device=x.device)
    for i in range(8): out[:, AWQ_ORDER[i]::8] = (x >> (4 * i)) & 0xF
    return out


def dequant_ref(qweight, qzeros, scales):
    """Reference: W^T [in, out] = (q - z) * s, groups along the input dimension."""
    iw, iz = unpack_ref(qweight), unpack_ref(qzeros); g = iw.shape[0] // iz.shape[0]
    return (iw - iz.repeat_interleave(g, 0)).to(scales.dtype) * scales.repeat_interleave(g, 0)


class AWQLinear(nn.Module):
    def __init__(self, in_f, out_f, group=128, bias=False):
        super().__init__(); self.in_features, self.out_features, self.group = in_f, out_f, group
        self.register_buffer("bias", torch.empty(out_f, dtype=torch.bfloat16, device="meta") if bias else None)   # Qwen2 q/k/v
        self.register_buffer("qweight", torch.empty(in_f, out_f // 8, dtype=torch.int32, device="meta"))
        self.register_buffer("qzeros", torch.empty(in_f // group, out_f // 8, dtype=torch.int32, device="meta"))
        self.register_buffer("scales", torch.empty(in_f // group, out_f, dtype=torch.float16, device="meta"))

    def forward(self, x):
        from vllm import _custom_ops as ops
        shp = x.shape; x2 = x.reshape(-1, shp[-1]).to(torch.float16)
        if x2.shape[0] >= 64:
            W = ops.awq_dequantize(self.qweight, self.scales, self.qzeros, 0, 0, 0)       # [in, out] fp16
            y = x2 @ W
        else:
            y = ops.awq_gemm(x2, self.qweight, self.scales, self.qzeros, 8)
        if self.bias is not None: y = y.float() + self.bias.float()
        return y.to(x.dtype).reshape(*shp[:-1], self.out_features)


def load_awq_llama(path, attn="rif", n_gpus=None):
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(path); cfg.torch_dtype = torch.bfloat16
    qc = getattr(cfg, "quantization_config", None); del cfg.quantization_config
    g = qc["group_size"] if isinstance(qc, dict) else 128
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg, attn_implementation=attn, dtype=torch.bfloat16)
    names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for layer in m.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for n in names:
                if hasattr(parent, n):
                    lin = getattr(parent, n); setattr(parent, n, AWQLinear(lin.in_features, lin.out_features, g, bias=lin.bias is not None))
    nG = n_gpus or torch.cuda.device_count(); nL = len(m.model.layers)
    dev_of = lambda li: torch.device(f"cuda:{min(nG - 1, li * nG // nL)}")
    dmap = {"model.embed_tokens": 0, "model.norm": nG - 1, "lm_head": nG - 1, "model.rotary_emb": 0}
    for li in range(nL): dmap[f"model.layers.{li}"] = dev_of(li).index

    def target(name):
        for k, v in sorted(dmap.items(), key=lambda kv: -len(kv[0])):
            if name == k or name.startswith(k + "."): return torch.device(f"cuda:{v}")
        raise KeyError(name)

    idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
    sd = {}
    for f in sorted(set(idx.values())):
        with safe_open(os.path.join(path, f), "pt") as fh:
            for k in fh.keys():
                t = fh.get_tensor(k)
                if t.is_floating_point() and not k.endswith(".scales"): t = t.to(torch.bfloat16)
                sd[k] = t.to(target(k))
    if "lm_head.weight" not in sd: sd["lm_head.weight"] = sd["model.embed_tokens.weight"].to(target("lm_head"))
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    missing = [k for k in missing if "rotary_emb" not in k]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    m.model.rotary_emb = type(m.model.rotary_emb)(config=cfg, device=torch.device("cuda:0"))
    from accelerate import dispatch_model
    m = dispatch_model(m, device_map={k: v for k, v in dmap.items()})
    m.hf_device_map = dmap
    return m.eval()


load_awq = load_awq_llama   # architecture-generic (Llama, Qwen2)

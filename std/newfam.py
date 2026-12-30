"""gpt-oss and Muse Glimmer support. The two classes below stand in for transformers' AutoTokenizer / AutoModelForCausalLM in the runners;
for every other model they call transformers unchanged (same objects, same prompts).

Both families reason before they answer and document no way to switch this off. For comparison with the other models, which answer directly,
the prompt uses the lowest documented reasoning level and opens the channel of the final answer (PREFILL). The templates print today's date;
it is pinned (DATE) so that prompts do not change from day to day. Weights: gpt-oss is expanded from MXFP4 to bf16 (same values)."""
import re
import transformers as _T

DATE = "2026-12-18"
PREFILL = {"gpt_oss": "<|channel|>final<|message|>", "muse_glimmer": " to=user<|message|>"}
LOW = {"gpt_oss": dict(reasoning_effort="low"), "muse_glimmer": dict(reasoning_strength="low")}
STOPS = {"gpt_oss": ("<|return|>", "<|end|>", "<|call|>"), "muse_glimmer": ("<|eot|>", "<|eom|>", "<|end_of_text|>")}


def family(tok):
    t = getattr(tok, "chat_template", None) or ""
    return "gpt_oss" if "<|channel|>final<|message|>" in t else "muse_glimmer" if "<|eot|>" in t and "Reasoning strength" in t else None


def final_text(raw, f):
    """Text of the final answer in a reply that may reason first (raw: decoded WITH special tokens); "" if the final message never started."""
    mark = PREFILL[f]
    if mark not in raw: return ""
    return re.split(r"<\|[a-z_]+\|>", raw.rsplit(mark, 1)[1])[0].strip()


def reason_stops(tok):
    """Stop tokens when the model may reason first: the end of the turn, not the end of the reasoning message."""
    f = family(tok); return {tok.eos_token_id} | {tok.convert_tokens_to_ids(x) for x in {"gpt_oss": ("<|return|>", "<|call|>"), "muse_glimmer": ("<|eot|>", "<|end_of_text|>")}[f]}


def stop_ids(tok):
    """Stop tokens: those used for every earlier model, plus the end-of-message tokens of the two families."""
    s = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|eot_id|>")}
    if "<turn|>" in tok.get_vocab(): s.add(tok.convert_tokens_to_ids("<turn|>"))       # Gemma 4: end of a turn
    f = family(tok)
    if f:
        s = {tok.eos_token_id} | {tok.convert_tokens_to_ids(x) for x in STOPS[f] if x in tok.get_vocab()}
    return s


class AutoTokenizer:
    @staticmethod
    def from_pretrained(*a, **k):
        tok = _T.AutoTokenizer.from_pretrained(*a, **k); f = family(tok)
        if f is None: return tok
        orig = tok.apply_chat_template

        def apply(msgs, add_generation_prompt=False, tokenize=True, return_tensors=None, direct=True, **kw):
            txt = orig(msgs, add_generation_prompt=add_generation_prompt, tokenize=False, **{**LOW[f], **kw})
            txt = re.sub(r"(Current date: )\d{4}-\d\d-\d\d", r"\g<1>" + DATE, txt, count=1)
            if add_generation_prompt:
                assert txt.endswith("<|start|>assistant"), txt[-40:]
                if direct: txt += PREFILL[f]
            if not tokenize: return txt
            r = tok(txt, add_special_tokens=False, return_tensors=return_tensors); return r["input_ids"]
        tok.apply_chat_template = apply
        return tok


class AutoModelForCausalLM:
    @staticmethod
    def from_pretrained(path, **k):
        mt = _T.AutoConfig.from_pretrained(path).model_type
        if mt == "gpt_oss":
            k["quantization_config"] = _T.Mxfp4Config(dequantize=True)
        if mt == "muse_glimmer":
            return _T.MuseGlimmerForConditionalGeneration.from_pretrained(path, **k)
        return _T.AutoModelForCausalLM.from_pretrained(path, **k)

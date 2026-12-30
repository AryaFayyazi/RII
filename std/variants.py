"""Baseline prompt/decoding variants shared by scripts/upd_run.py and scripts/fcfresh_run.py (added 2026-12-08 for the
baseline comparison; base prompts are unchanged when no variant is selected).

order "rev"  : the numbered fact lines are presented newest first (serial numbers kept) — "structured context ordering"
               (suggested as a mitigation by arXiv 2603.00270; not evaluated there).
cot          : the concise-answer instruction is replaced by: list the facts about the subject with serial numbers, choose the
               newest relevant one, finish with "Final answer: <answer>"; scored on the text after the last "Final answer:".
think        : chat-template thinking mode (Qwen3 enable_thinking=True); scored on the text after the last "</think>".
Templates that do not know enable_thinking are never passed it (prompts byte-identical to earlier runs)."""
import re

CONCISE = ("You should give a very concise answer without saying other words for the question **only** from the knowledge pool "
           "you have memorized rather than the real facts in real world.")
COT_RULE = "You should answer the question **only** from the knowledge pool you have memorized rather than the real facts in real world."
COT_TAIL = (" \nFirst list, with their serial numbers, every fact in the knowledge pool about the subject of the question. Then choose "
            "the newest relevant fact (the largest serial number) and end with one line of the form \"Final answer: <answer>\".")


def suffix(order, cot, think):
    return ("|rev" if order == "rev" else "") + ("|cot" if cot else "") + ("|think" if think else "")


def order_lines(lines, order):
    return list(reversed(lines)) if order == "rev" else list(lines)


def query(QUERY, cot):
    if not cot: return QUERY
    assert CONCISE in QUERY and QUERY.endswith(" \nAnswer:"), "unexpected QUERY text"
    return QUERY.replace(CONCISE, COT_RULE)[: -len(" \nAnswer:")] + COT_TAIL


def tmpl_kwargs(tok, think):
    t = tok.chat_template or ""
    if "enable_thinking" in t: return dict(enable_thinking=bool(think))
    assert not think, "thinking mode requested but the chat template has no enable_thinking"
    return {}


def extract(raw, cot, think):
    s = raw
    if think and "</think>" in s: s = s.rsplit("</think>", 1)[1]
    elif think: s = ""                                    # thinking never finished within max_new: no answer
    if cot:
        m = list(re.finditer(r"final answer\s*:\s*", s, re.I))
        s = s[m[-1].end():] if m else (s.strip().splitlines() or [""])[-1]
    return s.strip()

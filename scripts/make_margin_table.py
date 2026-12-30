"""paper/tab_margin.tex from MB_baselines.json (scripts/ma_baselines.py). Usage: make_margin_table.py MB_baselines.json OUT.tex"""
import json, sys
D = json.load(open(sys.argv[1])); M = D["models"]; f = lambda x: f"{x:.3f}".replace("0.", ".", 1)
N = dict(q7="Qwen2.5-7B", q14="Qwen2.5-14B", q72="Qwen2.5-72B", q3="Qwen3-8B", q30="Qwen3-30B-A3B", m7="Mistral-7B", l8="Llama-3.1-8B", l70="Llama-3.3-70B", gm12="Gemma-3-12B", gm27="Gemma-3-27B", muse30="Muse-Glimmer-30B", oss20=r"gpt-oss-20b$^\dagger$", q38=r"Qwen3.8-27B$^\dagger$", gm4=r"Gemma-4-31B$^\dagger$")
K = ["majority", "att", "trace", "att_fit", "trace_fit", "pred"]; L = []
for t, n in N.items():
    o = M[t]; c = o["confusion"]; L.append(" & ".join([n, *(rf"\textbf{{{f(o['acc'][k])}}}" if k == "pred" else f(o["acc"][k]) for k in K), f(o["bal"]["trace_fit"]), rf"\textbf{{{f(o['bal']['pred'])}}}", *(str(c[k]) for k in ("tp", "fn", "fp", "tn"))]) + r" \\")
a, b = D["mean"]["acc"], D["mean"]["bal"]; L += [r"\midrule", " & ".join(["Mean / total", *(rf"\textbf{{{f(a[k][0])}}}" if k == "pred" else f(a[k][0]) for k in K), f(b["trace_fit"][0]), rf"\textbf{{{f(b['pred'][0])}}}", *(f"{sum(o['confusion'][k] for o in M.values()):,}".replace(",", "{,}") for k in ("tp", "fn", "fp", "tn"))]) + r" \\"]
open(sys.argv[2], "w").write("\n".join(L) + "\n")

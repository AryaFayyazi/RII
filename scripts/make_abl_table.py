"""Appendix table "Which parts of RII are needed" (PREREGISTRATION RV-B), from the output of scripts/abl_analyze.py (RV_abl_analysis_TAG.json).
Rows per model: base, RII, and the three arms with one part changed; columns PI-LLM, FC-Fresh changed / unchanged / re-mentioned, and the
difference to RII on changed and unchanged facts with 95% intervals (contexts resampled). Models whose file is missing are left out.
Usage: python scripts/make_abl_table.py RESULTS_DIR   (writes paper/tab_abl.tex)"""
import json, os, sys
R = sys.argv[1]; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = [("q7", "Qwen2.5-7B", "g:ci30d4+frz+csk4:80:src:q", "g:ci30d4+frz:80:src:q", "without the sink rule", "g:cw1d4+frz+csk4:80:src:q"),
          ("l8", "Llama-3.1-8B", "g:ci30d4+frz:80:src:q", "g:ci30d4+frz+csk4:80:src:q", "with the sink rule", "g:cw1d4+frz:80:src:q")]
f3 = lambda v: f"{v:.3f}".replace("0.", ".", 1) if v < 1 else "1.00"
s3 = lambda v: f"{v:+.3f}".replace("0.", ".", 1)
def diff(x):
    d, lo, hi = x; tag = r"\up" if lo > 0 else r"\down" if hi < 0 else r"\nsig"
    return tag + "{" + s3(d) + "} " + r"\ci{" + s3(lo).lstrip("+") + "}{" + s3(hi).lstrip("+") + "}"
out = []
for t, name, U, sink, sinklab, cw in MODELS:
    f = f"{R}/RV_abl_analysis_{t}.json"
    if not os.path.exists(f): print("missing", t); continue
    D = json.load(open(f)); assert set(D) == {"base", U, sink, cw, "g:frz:80:src:q"}, (t, sorted(D))
    out.append(r"\addlinespace[1pt]\multicolumn{7}{@{}l}{\grp{" + name + "}}" + r"\\")
    for arm, lab in (("base", "Base model"), (U, r"\rii{}"), (sink, "\\rii{} " + sinklab), (cw, r"Cue match without the surprisal filter"), ("g:frz:80:src:q", r"Attention only (no gate)")):
        e = D[arm]; cells = [f3(e["pi"]), f3(e["changed"]), f3(e["unchanged"]), f3(e["re-mentioned"])]
        d = [r"\textit{\textcolor{ink2}{reference}}"] * 2 if arm == U else [diff(e["changed-RII"]), diff(e["unchanged-RII"])]
        if max(e[k] for k in ("pi", "changed", "unchanged", "re-mentioned")) == 0: lab += r"$^b$"     # b: the answer format breaks (docs/rii.md RV-B)
        out.append((r"\rowcolor{jadebg}" if arm == U else "") + r"\quad " + lab + " & " + " & ".join(cells + d) + r" \\")
open(os.path.join(ROOT, "paper", "tab_abl.tex"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

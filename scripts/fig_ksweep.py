"""Head-count sweep (PREREG K): gain of RII over the base model against the number of heads K, one panel per model (MEASURED:
KS_analysis_<tag>.json written by scripts/ksweep_analyze.py; models whose file is missing are left out and named on stdout).
Usage: python scripts/fig_ksweep.py [RESULTS_DIR]   (writes docs/figs/paper_fig11_ksweep.pdf)"""
import json, os, sys
RES = sys.argv[1] if len(sys.argv) > 1 else "/path/to/results/rii"
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "docs", "figs")
JADE, PLUM, INK, INK2, GRID = "#12936f", "#93246f", "#1c1620", "#574f5c", "#ebe6ed"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
MODELS = [("q7", "Qwen2.5-7B"), ("q14", "Qwen2.5-14B"), ("q3", "Qwen3-8B"), ("m7", "Mistral-7B"), ("l8", "Llama-3.1-8B"), ("oss20", "gpt-oss-20b"), ("muse30", "Muse-Glimmer-30B")]
have = [(t, n, json.load(open(f"{RES}/KS_analysis_{t}.json"))[t]) for t, n in MODELS if os.path.exists(f"{RES}/KS_analysis_{t}.json")]
print("drawn:", [n for _, n, _ in have], "missing:", [n for t, n in MODELS if t not in [h[0] for h in have]])
KS = [1, 4, 8, 16, 32, 64, 128]; x = np.arange(len(KS)); N = len(have)
fig, axs = plt.subplots(2, N, figsize=(6.75, 2.75), sharex=True, sharey="row", squeeze=False, gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.16, wspace=.12))
def line(ax, vals, col, mk, ls="-", dx=0):
    v = np.array(vals); ax.fill_between(x, v[:, 1], v[:, 2], color=col, alpha=.13, lw=0); ax.plot(x, v[:, 0], color=col, lw=1.4, ls=ls, marker=mk, ms=3.4, mec="white", mew=.5, zorder=3)
for c, (t, n, d) in enumerate(have):
    k = d["k"]; a, b = axs[0, c], axs[1, c]
    line(a, [k[str(q)]["changed"]["diff"] for q in KS], JADE, "o")
    line(b, [k[str(q)]["unchanged"]["diff"] for q in KS], PLUM, "o"); line(b, [k[str(q)]["hot_ok"] for q in KS], INK, "s", (0, (3, 1.5)))
    a.set_title(n, fontweight="bold", pad=5, fontsize=6.4)
    ks = d["pick"]["0.1"]["K"]                                                 # conformal choice at the 10% limit (K-Cal only; 0 = RII off)
    if ks: v = k[str(ks)]["changed"]["diff"][0]; a.plot(KS.index(ks), v, "o", ms=7.5, mfc="none", mec=INK, mew=.9, zorder=4)
    else: a.text(.97, .32, "rule: off", transform=a.transAxes, ha="right", va="bottom", fontsize=6, color=INK2)
    for ax in (a, b):
        ax.axvline(3, color=INK2, lw=.7, ls=(0, (2, 2)), zorder=1); ax.axhline(0, color=INK2, lw=.6, zorder=1); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0, pad=2)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    b.set_xticks(x); b.set_xticklabels([str(q) if N <= 4 or q in (1, 4, 16, 64) else "" for q in KS])
axs[0, 0].set_ylabel("gain on\nchanged facts"); axs[1, 0].set_ylabel("change on other\nquestions"); fig.supxlabel("number of heads K (dashed: 16, used in the paper)", x=0.2, fontsize=7, color=INK2, y=-0.01)
h = [plt.Line2D([], [], color=INK, marker="o", ms=7.5, mfc="none", mew=.9, lw=0), plt.Line2D([], [], color=PLUM, marker="o", ms=3.4, lw=1.4), plt.Line2D([], [], color=INK, marker="s", ms=3.4, lw=1.4, ls=(0, (3, 1.5)))]
fig.legend(h, ["chosen by calibration (10% limit)", "unchanged facts", "HotpotQA"], fontsize=6.5, frameon=False, loc="lower right", bbox_to_anchor=(0.905, -0.035), ncol=3, handlelength=2, borderpad=0, columnspacing=1.2)
fig.savefig(f"{OUT}/paper_fig11_ksweep.pdf", bbox_inches="tight", pad_inches=.02); fig.savefig(os.path.join(os.environ.get("PREV", OUT), "paper_fig11_ksweep.png"), dpi=220, bbox_inches="tight")

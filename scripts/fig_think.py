"""Accuracy on changed facts against the thinking budget, with the answer given without and with RII (PREREGISTRATION W).
Usage: python scripts/fig_think.py RESULTS_DIR [PREFIX=W]   reads PREFIX_analysis_TAG.json (scripts/think_analyze.py --json) -> docs/figs/paper_fig12_think.pdf"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
RES = sys.argv[1]; PRE = sys.argv[2] if len(sys.argv) > 2 else "W"; OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figs")
JADE, PLUM, INK, INK2, GRID = "#12936f", "#93246f", "#1c1620", "#574f5c", "#ebe6ed"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "pdf.fonttype": 42, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
M = [(t, n) for t, n in (("q3", "Qwen3-8B"), ("oss20", "gpt-oss-20b"), ("q38", "Qwen3.8-27B")) if os.path.exists(f"{RES}/{PRE}_analysis_{t}.json")]
B = ["0", "32", "64", "128", "256", "512", "full"]; x = np.arange(len(B))
fig, axs = plt.subplots(1, len(M), figsize=(3.25, 1.5), sharey=True, squeeze=False, gridspec_kw=dict(wspace=.08)); axs = axs[0]
for ax, (t, n) in zip(axs, M):
    d = json.load(open(f"{RES}/{PRE}_analysis_{t}.json")); b = np.array([d[f"changed|{k}"]["base"] for k in B]); l = np.array([d[f"changed|{k}"]["late"] for k in B])
    ax.fill_between(x, b, l, where=l >= b, interpolate=True, color=JADE, alpha=.18, lw=0); ax.plot(x, b, color=PLUM, lw=1.4, marker="o", ms=3.2, mec="white", mew=.5); ax.plot(x, l, color=JADE, lw=1.4, marker="o", ms=3.2, mec="white", mew=.5)
    for i, k in enumerate(B):                                           # significant gains in bold
        e, lo, hi = d[f"changed|{k}"]["diff"]
        if lo > 0 and e > .1 and k != "32": ax.text(i + (.1 if k == "0" else .08), (b[i] + l[i]) / 2 - (.045 if k == "0" else 0), f"+{e:.2f}".replace("0.", "."), ha="left" if k == "0" else "right", va="center", fontsize=5.4, color=JADE, fontweight="bold")
        elif lo > 0: ax.annotate(f"+{e:.2f}".replace("0.", "."), (i, l[i]), xytext=(-3 if k == "128" else 0, 4), textcoords="offset points", ha="right" if k == "128" else "center", fontsize=5.4, color=JADE, fontweight="bold")
    ax.set_title(n, fontweight="bold", pad=4); ax.set_xticks(x); ax.set_xticklabels([k if k in ("0", "64", "256") else "no limit" if k == "full" else "" for k in B]); ax.set_xlim(-.4, len(B) - .6); ax.set_ylim(0, 1.04)
    ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0, pad=2); [sp.set_visible(False) for sp in ax.spines.values()]
axs[0].set_ylabel("accuracy on\nchanged facts"); fig.supxlabel("thinking tokens before the answer", fontsize=7, color=INK2, y=-.1)
axs[0].text(6.2, .24, "answer with RII", color=JADE, fontsize=6.2, fontweight="bold", ha="right"); axs[0].text(6.2, .10, "answer without", color=PLUM, fontsize=6.2, fontweight="bold", ha="right")
fig.savefig(f"{OUT}/paper_fig12_think.pdf" if PRE == "W" else os.path.join(os.environ["PREV"], "fig12_dev.pdf"), bbox_inches="tight", pad_inches=.02)
fig.savefig(os.path.join(os.environ.get("PREV", OUT), "paper_fig12_think.png"), dpi=260, bbox_inches="tight")

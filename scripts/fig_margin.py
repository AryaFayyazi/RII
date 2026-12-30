"""Margin of Proposition 2 (PREREGISTRATION MA; MEASURED: scripts/ma_analyze.py, scripts/ma_post.py).
(a) share of questions in which the inhibited heads attend more to the latest value than to all stale ones: without RII, predicted from the attention without RII, measured with RII.
(b) trace on the median stale value minus trace on the latest value (5, 25, 50, 75, 95%), and the share of stale values with more trace than the latest. (c) the same prediction while beta (six models) or the number of heads (Muse) changes.
Usage: python scripts/fig_margin.py RESULTS_DIR   (writes docs/figs/paper_fig_margin.pdf)"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.lines import Line2D
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "docs", "figs"); R = sys.argv[1]
JADE, PLUM, INK, INK2, GRID = "#12936f", "#93246f", "#1c1620", "#574f5c", "#ebe6ed"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "text.color": INK})
D = json.load(open(f"{R}/MA_analysis.json")); Q = json.load(open(f"{R}/MA_post.json")); M = D["models"]; FAIL = ("oss20", "q38", "gm4")
NAMES = dict(q7="Qwen2.5-7B", q14="Qwen2.5-14B", q72="Qwen2.5-72B", q3="Qwen3-8B", q30="Qwen3-30B-A3B", m7="Mistral-7B", l8="Llama-3.1-8B", l70="Llama-3.3-70B", gm12="Gemma-3-12B", gm27="Gemma-3-27B",
             oss20="gpt-oss-20b", muse30="Muse-Glimmer-30B", q38="Qwen3.8-27B", gm4="Gemma-4-31B")
T = sorted(M, key=lambda t: (t not in FAIL, M[t]["order_pred"])); Y = {t: n + (.7 if t not in FAIL else 0) for n, t in enumerate(T)}
fig = plt.figure(figsize=(6.75, 2.35)); g = fig.add_gridspec(1, 3, width_ratios=[1.25, .95, 1.15], wspace=.1); a = fig.add_subplot(g[0]); b = fig.add_subplot(g[1], sharey=a)
g2 = fig.add_gridspec(1, 3, width_ratios=[1.25, .95, 1.15], wspace=.34); c = fig.add_subplot(g2[2])
for t in T:
    y = Y[t]; col = PLUM if t in FAIL else JADE; m = M[t]; a.plot([m["order_base"], m["order_rii"]], [y, y], color=col, alpha=.25, lw=2.2, solid_capstyle="round", zorder=1)
    a.scatter([m["order_base"]], [y], s=12, color=INK2, marker="|", lw=1.1, zorder=3); a.plot(Q[t]["pred_ci"], [y + .0, y], color=INK, lw=.7, zorder=4)
    a.scatter([m["order_rii"]], [y], s=20, color=col, edgecolors="white", lw=.5, zorder=3); a.scatter([m["order_pred"]], [y], s=15, facecolor="white", edgecolors=INK, lw=.9, marker="D", zorder=5)
    d = m["diff"]; b.plot([d[0], d[4]], [y, y], color=col, alpha=.3, lw=1.2, solid_capstyle="round"); b.plot([d[1], d[3]], [y, y], color=col, lw=3.2, solid_capstyle="butt"); b.scatter([d[2]], [y], s=9, color="white", edgecolors=col, lw=.8, zorder=4)
    b.text(.5, y, f"{100 * m['above']:.0f}%", fontsize=6, color=col, ha="right", va="center", fontweight="bold")
a.set_yticks([Y[t] for t in T]); a.set_yticklabels([NAMES[t] for t in T], fontsize=6.3)
for l, t in zip(a.get_yticklabels(), T): l.set_color(PLUM if t in FAIL else INK)
a.set_xlim(-.03, 1); a.set_xticks([0, .25, .5, .75, 1]); a.set_xticklabels(["0", ".25", ".5", ".75", "1"]); a.set_xlabel("share of questions, latest value ahead"); a.set_title("a  Latest value ahead in attention", loc="left", fontweight="bold")
h = [Line2D([], [], marker="|", color=INK2, ls="", ms=4, mew=1.1), Line2D([], [], marker="D", mfc="white", mec=INK, ls="", ms=3.6, mew=.9), Line2D([], [], marker="o", color=JADE, mec="white", ls="", ms=4.6)]
a.legend(h, ["without RII", "predicted", "measured with RII"], fontsize=5.8, loc="lower right", frameon=False, handletextpad=.1, borderpad=0, labelspacing=.25, bbox_to_anchor=(1.03, -.01))
b.tick_params(labelleft=False); b.axvline(0, color=INK2, lw=.6, zorder=0); b.set_xlabel("difference in trace"); b.set_xlim(-.12, .5); b.set_xticks([0, .2, .4]); b.text(.5, 13.35 + .75, "stale higher", fontsize=5.8, color=INK2, ha="right", va="bottom"); b.set_title("b  Trace, stale minus latest", loc="left", fontweight="bold")
c.plot([0, 1], [0, 1], color=INK2, lw=.7, ls=(0, (3, 2)), zorder=1); S = D["arms"]
for t in ("q7", "q14", "q3", "m7", "l8", "gm12"):
    p = np.array([[S[f"{t}/K16B{B}"][k] for k in ("order_pred", "order_rii")] for B in (10, 20, 40, 80, 160)]); c.plot(p[:, 0], p[:, 1], color=JADE, lw=.7, alpha=.45, zorder=2); c.scatter(p[:, 0], p[:, 1], s=[5, 8, 12, 17, 23], color=JADE, edgecolors="white", lw=.4, zorder=3)
p = np.array([[S[f"muse30/K{K}B80"][k] for k in ("order_pred", "order_rii")] for K in (1, 4, 8, 16, 64)]); c.scatter(p[:, 0], p[:, 1], s=16, marker="s", color=PLUM, edgecolors="white", lw=.4, zorder=4)
c.set_xlim(-.03, 1); c.set_ylim(-.03, 1); c.set_xticks([0, .5, 1]); c.set_yticks([0, .5, 1]); c.set_xlabel("predicted share"); c.set_ylabel("measured share", labelpad=1); c.set_title("c  Other strengths and head counts", loc="left", fontweight="bold")
c.legend([Line2D([], [], marker="o", color=JADE, mec="white", ls="", ms=4.4), Line2D([], [], marker="s", color=PLUM, mec="white", ls="", ms=4.2)], [r"$\beta$ from 10 to 160, six models", "1 to 64 heads, Muse"], fontsize=5.8, loc="lower right", frameon=False, handletextpad=.1, borderpad=0, labelspacing=.25)
for x, gx in ((a, "x"), (b, "x"), (c, "both")):
    x.grid(axis=gx, color=GRID, lw=.6); x.set_axisbelow(True); x.tick_params(length=0, pad=2)
    for s in ("top", "right", "left"): x.spines[s].set_visible(False)
a.set_ylim(-.7, 14.9)
fig.savefig(f"{OUT}/paper_fig_margin.pdf", bbox_inches="tight", pad_inches=.02); fig.savefig(os.path.join(os.environ.get("PREV", OUT), "paper_fig_margin.png"), dpi=220, bbox_inches="tight")

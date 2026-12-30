"""FC-Mix (PREREGISTRATION RV-A): RII - base against the share p of later mentions that are updates (MEASURED: scripts/mix_analyze.py, scripts/mix_sensitivity.py).
(a) one panel per model: gain on all questions, single contexts as dots, with the break-even share of the registered line and of the curve between the levels.
(b) changed and kept attributes, mean of the four models. Also writes docs/figs/fcmix.json, the values drawn in Figure 4b (make_paper_figs.py).
Usage: python scripts/fig_mix.py RESULTS_DIR   (writes docs/figs/paper_fig_mix.pdf)"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "docs", "figs")
JADE, PLUM, INK, INK2, GRID = "#12936f", "#93246f", "#1c1620", "#574f5c", "#ebe6ed"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mix_analyze import per_context
R = sys.argv[1]; D = json.load(open(f"{R}/RV_mix_analysis_all.json")); S = json.load(open(f"{R}/RV_mix_sensitivity.json"))
P = ["0.0", "0.25", "0.5", "0.75", "1.0"]; x = np.array([float(p) for p in P]); r = D["pooled"]
NAMES = {"q7": "Qwen2.5-7B", "q14": "Qwen2.5-14B", "l8": "Llama-3.1-8B", "m7": "Mistral-7B"}
get = lambda d, cat, ps=P: np.array([[d[p][cat][k] for k in ("diff", "lo", "hi")] for p in ps])
v = get(r, "all"); json.dump(dict(p=x.tolist(), pooled=dict(diff=v[:, 0].tolist(), lo=v[:, 1].tolist(), hi=v[:, 2].tolist()), models={t: dict(diff=get(D[t], "all")[:, 0].tolist()) for t in NAMES},
                                  break_even={k: S["pooled"][k] for k in ("line", "piecewise", "monotone")}), open(f"{OUT}/fcmix.json", "w"), indent=1)
fig = plt.figure(figsize=(6.75, 1.95)); g = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, .32, 1.75], wspace=.12); ax0 = None
for n, (t, name) in enumerate(NAMES.items()):
    a = fig.add_subplot(g[n], sharey=ax0); ax0 = ax0 or a; w = get(D[t], "all"); c = per_context(f"{R}/RV_mix_{t}.json")
    a.fill_between(x, w[:, 1], w[:, 2], color=JADE, alpha=.16, lw=0); a.plot(x, w[:, 0], color=JADE, lw=1.5, marker="o", ms=3.2, mec="white", mew=.5, zorder=3)
    G = np.array([[c[i]["all"][1] - c[i]["all"][0] for i in sorted(c) if abs(c[i]["p"] - p) < 1e-9] for p in x]); a.scatter(np.repeat(x, G.shape[1]), G.ravel(), s=4, color=JADE, alpha=.45, lw=0, zorder=2)
    assert np.allclose(G.mean(1), w[:, 0], atol=1e-6); s_, i_ = np.polyfit(np.repeat(x, G.shape[1]), G.ravel(), 1); a.plot([0, 1], [i_, i_ + s_], color=INK2, lw=.8, ls=(0, (3, 2)), zorder=2)
    lin, pw = S[t]["line"][0], S[t]["piecewise"][0]; a.scatter([lin], [0], marker="v", s=20, color="white", edgecolors=INK2, lw=.9, zorder=5); a.scatter([pw], [0], marker="v", s=20, color=JADE, edgecolors="white", lw=.5, zorder=6)
    a.text(.04, .97, f"{name}\nbreak-even {pw:.2f} / {lin:.2f}", transform=a.transAxes, fontsize=5.9, va="top", linespacing=1.25)
    if n: a.tick_params(labelleft=False)
    else: a.set_ylabel("RII $-$ base, all questions"); a.set_title("a  Gain over all questions, by model", loc="left", fontweight="bold")
ax0.set_ylim(-.25, .48); b = fig.add_subplot(g[5])
for cat, col, lab in (("changed", JADE, "changed"), ("kept", PLUM, "still valid")):
    ps = [p for p in P if cat in r[p]]; xv = np.array([float(p) for p in ps]); w = get(r, cat, ps)
    b.fill_between(xv, w[:, 1], w[:, 2], color=col, alpha=.16, lw=0); b.plot(xv, w[:, 0], color=col, lw=1.6, marker="o", ms=3.4, mec="white", mew=.5); b.annotate(lab, (xv[-1], w[-1, 0]), xytext=(5, 0), textcoords="offset points", fontsize=6.2, color=col, va="center", fontweight="bold")
b.set_title("b  By kind of attribute", loc="left", fontweight="bold"); b.set_xlim(-.05, 1.36)
for a in fig.axes:
    a.axhline(0, color=INK2, lw=.6, zorder=1); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0, pad=2)
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
    a.set_xticks(x); a.set_xticklabels(["0", "", ".5", "", "1"])
fig.text(.37, -.045, "share of later mentions that are updates", fontsize=7, color=INK2, ha="center"); b.set_xlabel("share of updates")
fig.savefig(f"{OUT}/paper_fig_mix.pdf", bbox_inches="tight", pad_inches=.02); fig.savefig(os.path.join(os.environ.get("PREV", OUT), "paper_fig_mix.png"), dpi=220, bbox_inches="tight")

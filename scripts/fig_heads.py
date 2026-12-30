"""Head maps: which attention heads RII selects in each model of the paper (models without a score file yet are skipped) (MEASURED: induction scores in RESULTS/<tag>_heads.pt,
written by scripts/pi_heads.py; selection = the 16 highest scores, exactly as in the runners). Drawn at printed size.
  paper_fig10_heads.pdf : (a) one grid per model, layer 1 at the top, one cell per head, selected heads in jade
                          (b) score against rank  (c) relative depth of the selected heads
Usage: python scripts/fig_heads.py [RESULTS_DIR]   (writes docs/figs/paper_fig10_heads.pdf and docs/figs/head_maps.json)"""
import json, os, sys
sys.argv = sys.argv[:2]; RES = sys.argv[1] if len(sys.argv) > 1 else "/path/to/results/rii"
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "docs", "figs")
JADE, PLUM, INK, INK2, GRID, CELL = "#12936f", "#93246f", "#1c1620", "#574f5c", "#ebe6ed", "#ece3ee"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
MODELS = [("q7", "Qwen2.5-7B"), ("q14", "Qwen2.5-14B"), ("q72", "Qwen2.5-72B"), ("q3", "Qwen3-8B"), ("q30", "Qwen3-30B-A3B"),
          ("m7", "Mistral-7B"), ("l8", "Llama-3.1-8B"), ("l70", "Llama-3.3-70B"), ("gm12", "Gemma-3-12B"), ("gm27", "Gemma-3-27B"),
          ("oss20", "gpt-oss-20b"), ("muse30", "Muse-Glimmer-30B"), ("q38", "Qwen3.8-27B"), ("gm4", "Gemma-4-31B")]
PENDING = {"muse30", "q38", "gm4"} - set(os.environ.get("WITH", "").split(","))       # enter the figure when their results enter the paper: WITH=muse30,q38,gm4
MODELS = [m for m in MODELS if m[0] not in PENDING and os.path.exists(f"{RES}/{m[0]}_heads.pt")]; NC = -(-len(MODELS) // 2); NR = 2
NOATT = {"q38"}                                                           # hybrid: only every fourth layer has attention heads (config.layer_types)
K = 16; S = {}; info = {}
for t, name in MODELS:
    s = torch.load(f"{RES}/{t}_heads.pt", map_location="cpu").float(); L, H = s.shape; order = s.flatten().argsort(descending=True)
    top = [(int(i) // H, int(i) % H) for i in order[:K]]; v = s.flatten()[order].numpy(); S[t] = (L, H, top, v); ATT = [l for l in range(L) if t not in NOATT or l % 4 == 3]; assert all(l in ATT for l, _ in top); N = len(ATT) * H; S[t] += (set(ATT), N)   # hybrid models: layers without attention heads stay blank
    info[t] = dict(model=name, layers=L, heads_per_layer=H, total=N, layers_with_heads=len(ATT), share=K / N, selected_layer_head_0based=top,
                   scores=[round(float(x), 4) for x in v[:K]], n_score_ge_half=int((v >= .5).sum()), score_rank17=round(float(v[K]), 4),
                   median_depth=float(np.median([(l + 1) / L for l, _ in top])))
json.dump(info, open(os.path.join(OUT, "head_maps.json"), "w"), indent=1)

ROW, BOT, TOPM = 1.60, 1.60, 0.36                                           # inches: one row of maps, the two panels below, top margin
FH = TOPM + NR * ROW + BOT; fig = plt.figure(figsize=(6.75, FH)); PH = 1.30; X0 = 0.040; DX = (1 - X0 + 0.004) / NC; W = DX - 0.028
HT = PH / FH; YR = lambda r: (BOT + (NR - 1 - r) * ROW + 0.27) / FH; IN = lambda y: y / FH
CM = LinearSegmentedColormap.from_list("score", ["#f3ecf4", "#d9b9d6", "#b0669f", "#6d1552"]); RAW = {t: torch.load(f"{RES}/{t}_heads.pt", map_location="cpu").float().numpy() for t, _ in MODELS}
for n, (t, name) in enumerate(MODELS):
    L, H, top, v, att, N = S[t]; r, c = divmod(n, NC); ax = fig.add_axes([X0 + c * DX, YR(r), W, HT]); sel = set(top); g = 0.16
    rest = [(l, h) for l in sorted(att) for h in range(H) if (l, h) not in sel]
    ax.add_collection(PatchCollection([Rectangle((h + g / 2, l + g / 2), 1 - g, 1 - g) for l, h in rest], facecolor=[CM(float(RAW[t][l, h])) for l, h in rest], edgecolor="none", rasterized=L * H > 1000))
    ex = max(0.0, H / 28 * 0.62 - 0.5 + g / 2); ey = max(0.0, L / 28 * 0.62 - 0.5 + g / 2)   # selected cells keep the same printed size in every model
    ax.add_collection(PatchCollection([Rectangle((h + g / 2 - ex, l + g / 2 - ey), 1 - g + 2 * ex, 1 - g + 2 * ey) for l, h in top],
                                      facecolor=JADE, edgecolor="white", linewidth=0.25, zorder=3))
    ax.set_xlim(-ex, H + ex); ax.set_ylim(L + ey, -ey); ax.set_xticks([]); ax.set_yticks([0.5, L - 0.5]); ax.set_yticklabels(["1", str(L)])
    ax.tick_params(length=0, pad=1.5); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_title(name, fontweight="bold", pad=10, fontsize=7); ax.text(H / 2, -0.028 * L, f"{K} of {N:,} ({100 * K / N:.1f}%)", ha="center", va="bottom", fontsize=5.6, color=INK2)
    if c == 0: ax.set_ylabel("layer", labelpad=-3)
    if n + NC >= len(MODELS): ax.set_xlabel("heads in the layer", labelpad=2, fontsize=6.5)
fig.text(0.006, IN(FH - 0.15), "a", fontweight="bold", fontsize=9)
if len(MODELS) % 2:                                                          # the free place in the grid explains the colors
    x0 = X0 + (NC - 1) * DX; kx = fig.add_axes([x0, YR(1) + HT * .15, W, HT * .7]); kx.set_xlim(0, 1); kx.set_ylim(0, 1); kx.axis("off")
    kx.add_patch(Rectangle((.02, .80), .10, .10, color=JADE, lw=0)); kx.text(.18, .85, "used by RII", fontsize=6.5, va="center", fontweight="bold", color=JADE)
    kx.text(.02, .58, "other heads,\nby retrieval score", fontsize=6.5, va="center", color=INK2); kx.imshow(np.linspace(0, 1, 64)[None], cmap=CM, extent=(.02, .95, .28, .38), aspect="auto")
    kx.set_xlim(0, 1); kx.set_ylim(0, 1); kx.text(.02, .24, "0", fontsize=6, va="top", color=INK2); kx.text(.95, .24, "1", fontsize=6, va="top", ha="right", color=INK2)
ax = fig.add_axes([0.065, IN(0.3975), 0.40, IN(1.1925)]); fig.text(0.006, IN(1.632), "b", fontweight="bold", fontsize=9)
for t, name in MODELS:
    L, H, top, v, att, N = S[t]; big = N > 5000
    ax.plot(np.arange(1, 257), v[:256], color=PLUM if big else JADE, lw=1.1, alpha=.95 if big else .55, zorder=3 if big else 2)
ax.axvline(16, color=INK, lw=0.7, ls=(0, (3, 2))); ax.text(17.5, 0.96, "16 heads (all models)", fontsize=6.2, va="top")
ax.set_xscale("log"); ax.set_xlim(1, 256); ax.set_ylim(0, 1.02); ax.set_xticks([1, 4, 16, 64, 256]); ax.set_xticklabels(["1", "4", "16", "64", "256"]); ax.minorticks_off()
ax.set_xlabel("rank of the head"); ax.set_ylabel("retrieval score"); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
ax.tick_params(length=0, pad=2)
ax.text(1.15, 0.20, "5,120 heads", color=PLUM, fontsize=6.5, fontweight="bold"); ax.text(1.15, 0.09, f"{min(x[5] for x in S.values() if x[5] < 5000):,} to {max(x[5] for x in S.values() if x[5] < 5000):,} heads", color=JADE, fontsize=6.5, fontweight="bold")
ax = fig.add_axes([0.635, IN(0.3975), 0.335, IN(1.1925)]); fig.text(0.505, IN(1.632), "c", fontweight="bold", fontsize=9)
for n, (t, name) in enumerate(MODELS):
    L, H, top, v, att, N = S[t]; y = len(MODELS) - n; d = sorted((l + 1) / L for l, _ in top)
    ax.plot([0, 1], [y, y], color=GRID, lw=.6, zorder=1); ax.scatter(d, [y] * K, s=13, color=JADE, alpha=.55, lw=0, zorder=2)
    ax.plot([np.median(d)] * 2, [y - .33, y + .33], color=INK, lw=1.2, zorder=3)
ax.set_yticks(range(len(MODELS), 0, -1)); ax.set_yticklabels([m[1] for m in MODELS]); ax.set_xlim(0, 1.02); ax.set_ylim(.3, len(MODELS) + .7)
ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["first", "", "middle", "", "last"]); ax.tick_params(length=0, pad=2)
for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
ax.set_xlabel("layer of the selected heads (bar: median)")
fig.savefig(os.path.join(OUT, "paper_fig10_heads.pdf"), dpi=600); fig.savefig(os.path.join(os.environ.get("PREV", OUT), "paper_fig10_heads.png"), dpi=220)
for t, d in info.items(): print(f"{d['model']:15s} {d['total']:5d} heads  share {100*d['share']:.2f}%  score>=.5: {d['n_score_ge_half']:2d}  16th {d['scores'][-1]:.2f}  17th {d['score_rank17']:.2f}  median depth {d['median_depth']:.2f}")

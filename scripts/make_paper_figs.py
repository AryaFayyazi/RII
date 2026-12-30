"""Paper figures, drawn at their printed size (ICML: column 3.25 in, text width 6.75 in) as vector PDFs with one type scale
(7 pt text, 6.5 pt ticks, 5.5-6 pt annotations), so every figure prints at the same font size and nothing is rescaled.
Data: point estimates are copied from docs/rii.md (RESULTS sections cited per figure). Per-unit points (streams, contexts, queries)
and per-bar CIs come from docs/figs/fig_cis.json, which scripts/fig_cis.py recomputes from the raw result files and asserts against
the logged values. Semantic colors throughout: plum = base / stale / earlier mention, jade = RII / latest value; citron and
lavender = the other reference arms. All pairs pass a color-vision-deficiency check (worst pair: OKLab dE 13.2, deutan); bars carry value
labels, so color is never the only cue.
Usage: python scripts/make_paper_figs.py   (writes docs/figs/paper_*.pdf)"""
import json, os, random, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyArrowPatch, Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

# Names kept for continuity: BLUE = accent (RII / latest, jade), ORANGE = base / stale (plum), AQUA and YELLOW = further reference arms.
BLUE, ORANGE, AQUA, YELLOW = "#12936f", "#93246f", "#bfae2f", "#8f7ad1"
BLUE_L, ORANGE_L = "#cfeadf", "#f0d9e8"
INK, INK2, GRID = "#1c1620", "#574f5c", "#ebe6ed"
PLUM_RAMP = ["#ffffff", "#f3dcea", "#dda3c6", "#b9559a", "#93246f", "#4d0f39"]      # sequential, matched in lightness step by step
JADE_RAMP = ["#ffffff", "#d3eee3", "#8fcfb6", "#3ba583", "#0c7a5b", "#043f2e"]
COL, FULL = 3.25, 6.75
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figs"); SAVE = os.environ.get("FIGS_OUT", OUT)
# The newest models (scripts/newmodels.py) enter every per-model figure with NEW=oss20,muse30,...; a model without a given result is left out of that figure.
NM = json.load(open(os.environ.get("NEWMODELS", os.path.join(OUT, "newmodels.json")))) if os.environ.get("NEW") else {}
NM = {t: NM[t] for t in os.environ.get("NEW", "").split(",") if t}
D = json.load(open(os.path.join(OUT, "fig_cis.json")))
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.constrained_layout.use": True,
                     "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02})
rng = random.Random(0)


def clean(ax, grid="y"):
    if grid: ax.grid(axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=2)


def save(fig, name):
    fig.savefig(os.path.join(SAVE, name)); plt.close(fig); print("wrote", name)   # exact printed size; no re-cropping


def grad(ax, x0, x1, y, lw, z=1, c0="#dda3c6", c1="#8fcfb6", a=1.0):     # connector from the base value (plum) to the RII value (jade)
    import numpy as np
    from matplotlib.collections import LineCollection
    t = np.linspace(x0, x1, 60); cm_ = LinearSegmentedColormap.from_list("g", [c0, "#f3ecdf", c1])
    ax.add_collection(LineCollection([[(p, y), (min(q + (x1 - x0) / 59, x1) if x1 > x0 else max(q + (x1 - x0) / 59, x1), y)] for p, q in zip(t[:-1], t[1:])], colors=[cm_(k / 58) for k in range(59)], lw=lw,
                                     alpha=a, zorder=z, capstyle="butt"), autolim=False)


def mean(v): return sum(v) / len(v)


# =============================================================================================================== Fig 1 (teaser)
# (a) top: cortical surface with the two regions of Wimber et al. (2015) at their published locations (scripts/render_cortex.py) and
# the recall data of Anderson, Bjork & Bjork (1994). (a) bottom: what each mention of a key retrieves while the context is read and the
# trace this leaves on each value (fig_cis RM, scripts/retrieval_map.py; mean over 128 keys). (b) measured readout attention of the
# 16 retrieval heads, all 128 test queries x 24 updates, and the top-1 answers (fig_cis TP, asserted against RESULTS Q). (c) PI-LLM
# strict accuracy base -> RII and logged paired differences (Table 1; RESULTS I, I/S2, L-1, N2, M, X secondary, Y2, T1-1).
import math
TP = D["TP"]; EX = TP["ex"]
PI10 = [("Qwen2.5-7B", .017, .733, .715), ("Qwen2.5-14B", .097, .763, .666), ("Gemma-3-27B", .202, .776, .574), ("Qwen3-8B", .171, .715, .545),
       ("Gemma-3-12B", .128, .526, .398), ("Qwen3-30B-A3B", .239, .561, .322), ("Qwen2.5-72B", .457, .664, .208),
       ("Llama-3.3-70B", .196, .370, .174), ("Llama-3.1-8B", .018, .110, .091), ("Mistral-7B", .012, .085, .073)]   # logged Δ
GRAY_M, GRAY_L = "#c9c9c9", "#f1f1f1"
W, H = FULL, 2.80
fig = plt.figure(figsize=(W, H), layout="none")
A = fig.add_axes([0, 0, 1, 1]); A.axis("off"); A.set_xlim(0, W); A.set_ylim(0, H); A.set_autoscale_on(False)
A_full, DY = A, 0.18                     # panels (a) and (c) are laid out in a frame shifted up by DY (above the facts row)
A_sh = fig.add_axes([0, DY / H, 1, (H - DY) / H]); A_sh.axis("off"); A_sh.set_xlim(0, W); A_sh.set_ylim(0, H - DY)
A_sh.set_autoscale_on(False); A_sh.patch.set_alpha(0); A = A_sh


def head(x, y, letter, title):
    A.text(x, y, letter, fontsize=8.5, fontweight="bold", va="baseline", color=INK)
    A.text(x + 0.14, y, title, fontsize=7.4, fontweight="bold", va="baseline", color=INK)


def sub(x, y, t): A.text(x, y, t, fontsize=5.6, fontweight="bold", va="baseline", color=INK2)


def tbar(p0, p1, color, lw, s=0.05):
    A.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw, solid_capstyle="round", zorder=3)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]; L = math.hypot(dx, dy); nx, ny = -dy / L, dx / L
    A.plot([p1[0] - nx * s, p1[0] + nx * s], [p1[1] - ny * s, p1[1] + ny * s], color=color, lw=lw + 0.5, solid_capstyle="butt", zorder=3)


def towards(c0, c1, r):
    d = math.hypot(c1[0] - c0[0], c1[1] - c0[1]); return (c0[0] + r * (c1[0] - c0[0]) / d, c0[1] + r * (c1[1] - c0[1]) / d)


for xs_ in (2.22, 4.74):
    A.plot([xs_, xs_], [0.12, 2.40], color=GRID, lw=0.7)
# ------------------------------------------------------------------------------------------------ (a)
head(0.04, H - DY - 0.15, "a", "Inhibit what a cue retrieved")
import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import matplotlib.patheffects as pe
# ---- brain: regions from Wimber et al. (2015, Nat. Neurosci. 18:582-589): right prefrontal peak MNI (48, 11, 31) and the ventral
# visual cortex ROI; the link (more prefrontal engagement, more competitor suppression) is their Fig. 5. Locations, not activations.
CX = np.load(os.path.join(OUT, "cortex_rh.npz")); im = CX["img"].astype(float) / 255; im = im[..., :3] * im[..., 3:] + 1 - im[..., 3:]; BWI = 1.34; sc_ = BWI / im.shape[1]; BHI = im.shape[0] * sc_
bx, by = 0.03, 1.385
bax = fig.add_axes([bx / W, (by + DY) / H, BWI / W, BHI / H]); bax.imshow(im, interpolation="none"); bax.axis("off")
ov = fig.add_axes([0, DY / H, 1, (H - DY) / H]); ov.axis("off"); ov.set_xlim(0, W); ov.set_ylim(0, H - DY); ov.patch.set_alpha(0)
pc, pt = [(bx + CX[k][0] * sc_, by + CX[k][1] * sc_) for k in ("ctrl", "trace")]
q0, q1 = (pc[0] - 0.06, pc[1] + 0.01), (pt[0] + 0.075, pt[1] + 0.105)     # inhibitory link, ends in a bar above the ROI
cp = ((q0[0] + q1[0]) / 2 - 0.06, max(q0[1], q1[1]) + 0.06)
th = math.atan2(q1[1] - cp[1], q1[0] - cp[0]); nx_, ny_ = -math.sin(th) * 0.048, math.cos(th) * 0.048
for c_, l0, l1 in (("white", 3.2, 4.0), (INK, 1.3, 1.9)):
    ov.add_patch(PathPatch(Path([q0, cp, q1], [1, 3, 3]), fc="none", ec=c_, lw=l0, capstyle="round", zorder=5 if c_ == "white" else 6))
    ov.plot([q1[0] - nx_, q1[0] + nx_], [q1[1] - ny_, q1[1] + ny_], color=c_, lw=l1, solid_capstyle="butt", zorder=5 if c_ == "white" else 6)
ov.text(pc[0] + 0.06, by + BHI + 0.035, "prefrontal control", fontsize=5.6, color=BLUE, fontweight="bold", ha="center", va="baseline")
ov.text(0.04, by + 0.015, "competing memory", fontsize=5.6, color=ORANGE, fontweight="bold", ha="left", va="top")
# ---- human recall, relative to unpracticed categories (Anderson, Bjork & Bjork 1994, JEP:LMC 20(5), Exp. 1, n = 36; category-cued
# recall after 20 min, p. 1068: practiced Rp+ 73.6%, competitor Rp- 37.5%, baseline Nrp 48.4%, both p < .0001 against Nrp).
RPp, RPm, NRP = 73.6, 37.5, 48.4
hx0, hy_, hs = 1.49, 1.68, 0.0160
for k, (v, col, lab) in enumerate(((RPp - NRP, BLUE, "practiced"), (RPm - NRP, ORANGE, "competitor"))):
    xk = hx0 + 0.17 + 0.32 * k
    A.add_patch(Rectangle((xk - 0.085, hy_), 0.17, v * hs, fc=col, ec="none", zorder=2))
    A.text(xk, hy_ + v * hs + (0.025 if v > 0 else -0.025), f"{v:+.1f}".replace("-", "−"), fontsize=6.2, fontweight="bold", color=col,
           ha="center", va="bottom" if v > 0 else "top")
    A.text(xk, hy_ + (-0.03 if v > 0 else 0.03), lab, fontsize=5.2, color=INK2, ha="center", va="top" if v > 0 else "bottom")
A.plot([hx0, hx0 + 0.66], [hy_, hy_], color=INK, lw=0.7, zorder=3)
A.text(hx0 + 0.33, by + BHI + 0.035, "Δ recall (points)", fontsize=5.6, color=INK, ha="center", va="baseline")
# ---- transformer: what each mention of the key retrieves (arcs; measured attention of the 16 retrieval heads, mean of 128 keys) and the
# trace it leaves on every value (bars; the quantity beta multiplies at the readout)
RM = D["RM"]; assert RM["n"] == 128 or os.environ.get("PROTO"), "run scripts/fig_cis.py"
RA, TF = np.array(RM["R"]), np.array(RM["F"]); nU = len(TF)
ax0, ax1, y0 = 0.14, 2.06, 0.555; X_ = np.linspace(ax0, ax1, nU); amax = RA.max()
pairs = sorted(((RA[j, i], i, j) for j in range(1, nU) for i in range(j)), key=lambda r: r[0])
for v, i, j in pairs:
    xi, xj = X_[i], X_[j]; r_ = (xj - xi) / 2; t_ = np.linspace(0, np.pi, 50)
    A.plot((xi + xj) / 2 + r_ * np.cos(t_), y0 + 0.030 + 0.56 * r_ * np.sin(t_), color=ORANGE, lw=0.25 + 1.5 * v / amax,
           alpha=min(1, 0.10 + 0.9 * (v / amax) ** 0.8), zorder=2, solid_capstyle="butt")
A.scatter(X_[:-1], [y0] * (nU - 1), s=6.5, color=ORANGE, zorder=4, lw=0); A.scatter(X_[-1:], [y0], s=15, color=BLUE, zorder=5, lw=0)
ts = 0.235 / TF.max()
for x_, v in zip(X_, TF):
    A.add_patch(Rectangle((x_ - 0.029, y0 - 0.045 - v * ts), 0.058, v * ts, fc=ORANGE, ec="none", zorder=2))
A.text(0.04, 1.205, "In an LLM, each mention of a key retrieves its earlier values", fontsize=5.6, color=INK, va="baseline")
A.text(ax1 + 0.045, y0 - 0.085, "latest value:\nalmost no trace", fontsize=5.6, color=BLUE, fontweight="bold", ha="right", va="top", linespacing=1.1)
A.text(0.36, y0 - 0.245, "trace → inhibition", fontsize=5.6, color=ORANGE, fontweight="bold", va="baseline")
A.text(0.04, 0.195, "1st value", fontsize=5.2, color=INK2, ha="left", va="baseline")
A.text(ax1 + 0.045, 0.195, "24th", fontsize=5.2, color=INK2, ha="right", va="baseline")

# ------------------------------------------------------------------------------------------------ (b)
A = A_full
head(2.32, H - 0.15, "b", "Where the retrieval heads look")
import numpy as np
from matplotlib.colors import PowerNorm
A.text(2.32, H - 0.31, "attention to each of a key's 24 values just before\nthe answer; 128 test queries (rows), Qwen2.5-7B", fontsize=5.3,
       color=INK2, va="top", linespacing=1.15)
UB, UU = np.array(TP["upd"]["base"]), np.array(TP["upd"]["U"]); assert UB.shape == (128, 24)
vmax = float(np.percentile(np.concatenate([UB.ravel(), UU.ravel()]), 99.5))
CMS, CML = LinearSegmentedColormap.from_list("stale", PLUM_RAMP), LinearSegmentedColormap.from_list("latest", JADE_RAMP)
NORM = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)
hx = [(2.60, "base", UB, ORANGE), (3.58, "+ RII", UU, BLUE)]; hw, hy0, hh = 0.88, 1.06, 1.10
wl, gp = 0.085, 0.018                                                   # the latest update's column is drawn wider, in jade, after a gap
for x0_, lab, M_, col in hx:
    ws_ = hw - wl - gp
    for xx, ww, mm_, cm_, ext in ((x0_, ws_, M_[:, :-1], CMS, (0.5, 23.5, 128.5, 0.5)), (x0_ + ws_ + gp, wl, M_[:, -1:], CML, (23.5, 24.5, 128.5, 0.5))):
        hax = fig.add_axes([xx / W, hy0 / H, ww / W, hh / H])
        hax.imshow(mm_, aspect="auto", cmap=cm_, norm=NORM, interpolation="nearest", extent=ext)
        hax.set_xticks([1, 12] if cm_ is CMS else [24]); hax.set_xticklabels(["1", "12"] if cm_ is CMS else ["24"], fontsize=5.4)
        hax.set_yticks([]); hax.tick_params(length=1.5, pad=1, width=0.5, colors=INK2)
        for sp in hax.spines.values(): sp.set_color(ORANGE if cm_ is CMS else BLUE); sp.set_linewidth(0.5)
    A.text(x0_ + hw / 2, hy0 + hh + 0.05, lab, fontsize=7.2, color=col, fontweight="bold", ha="center", va="baseline")
A.text(3.53, hy0 - 0.17, "update of the key (1 = first value, 24 = latest)", fontsize=5.0, color=INK2, ha="center", va="baseline")
cb_lab = A.text(4.545, hy0 + hh + 0.05, "attn.", fontsize=5.0, color=INK2, ha="center", va="baseline")
A.text(2.52, hy0 + hh / 2, "128 queries", fontsize=5.0, color=INK2, rotation=90, ha="center", va="center")
import matplotlib as mpl
for xx, cm_ in ((4.515, CMS), (4.555, CML)):                            # one scale, two hues: earlier values | latest value
    cb = fig.add_axes([xx / W, hy0 / H, 0.04 / W, hh / H]); cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=NORM, cmap=cm_), cax=cb)
    cbar.outline.set_linewidth(0.3)
    if cm_ is CMS: cbar.set_ticks([])
    else: cbar.set_ticks([0, 0.05, 0.2]); cbar.ax.set_yticklabels(["0", ".05", ".2"], fontsize=5.2)
    cbar.ax.tick_params(length=1.2, pad=1, width=0.4, colors=INK2)
# top-1 answer: which update's value the greedy token begins (non-ambiguous keys)
A.text(2.32, 0.74, f"most likely next token begins the …   (n = {TP['n_na']})", fontsize=5.3, color=INK2, va="baseline")
SEG = [("first value", ORANGE, "white"), ("values 2–23", ORANGE_L, ORANGE), ("latest value", BLUE, "white"), ("none", GRID, INK2)]
bx0_, bw_ = 2.74, 1.86
for yb, lab, a_, col in ((0.61, "base", "base", ORANGE), (0.45, "+ RII", "U", BLUE)):
    pk = TP["pick"][a_]; parts = [pk[0], sum(pk[1:23]), pk[23], pk[24]]; assert abs(sum(parts) - 1) < 1e-6
    A.text(bx0_ - 0.05, yb, lab, fontsize=5.8, color=col, fontweight="bold", ha="right", va="center")
    x_ = bx0_
    for v, (nm, fc, tc) in zip(parts, SEG):
        w_ = v * bw_
        if w_ > 0: A.add_patch(Rectangle((x_, yb - 0.065), w_ - 0.008, 0.13, fc=fc, ec="none", zorder=3))
        if w_ > 0.17: A.text(x_ + w_ / 2, yb, f"{100 * v:.0f}%", fontsize=5.2, color=tc, ha="center", va="center", zorder=4,
                             fontweight="bold")
        x_ += w_
lx = 2.74
for nm, fc, tc in SEG[:3]:
    A.add_patch(Rectangle((lx, 0.275), 0.07, 0.06, fc=fc, ec=ORANGE if fc == ORANGE_L else "none", lw=0.4))
    A.text(lx + 0.10, 0.305, nm, fontsize=5.0, color=INK2, va="center"); lx += 0.12 + 0.034 * len(nm) + 0.08

# ------------------------------------------------------------------------------------------------ (c)
A = A_sh
head(4.84, H - DY - 0.15, "c", "Proactive interference")
A.text(4.84, 2.20, "0.017", fontsize=10, color=ORANGE, fontweight="bold", va="baseline")
A.text(5.27, 2.20, "→", fontsize=9, color=INK2, va="baseline")
A.text(5.50, 2.20, "0.733", fontsize=10, color=BLUE, fontweight="bold", va="baseline")
A.text(6.00, 2.25, "PI-LLM, Qwen2.5-7B", fontsize=5.1, color=INK2, va="baseline")
A.text(6.00, 2.17, "24 updates per key", fontsize=5.1, color=INK2, va="baseline")
cax = fig.add_axes([5.47 / W, (0.42 + DY) / H, 0.86 / W, 1.56 / H])
NS = {v["name"] for v in NM.values() if "pi" in v and v["pi"][3] <= 0 <= v["pi"][4]}   # interval includes 0 (the ten earlier models all exclude it)
PI10 = sorted(PI10 + [(v["name"], *v["pi"][:3]) for v in NM.values() if "pi" in v], key=lambda r: -r[3])
for yy, (mm, b, u, dd) in enumerate(PI10[::-1]):
    grad(cax, b, u, yy, 2.4)
    cax.scatter([b], [yy], s=10, color=ORANGE, zorder=3, edgecolors="white", linewidths=0.4)
    cax.scatter([u], [yy], s=12, color=BLUE, zorder=3, edgecolors="white", linewidths=0.4)
    cax.text(1.04, yy, f"{dd:+.3f}".replace("0.", ".", 1).replace("-", "−"), transform=cax.get_yaxis_transform(), fontsize=5.3, va="center", color=INK2 if mm in NS else INK)
cax.text(1.04, len(PI10) - 0.2, "Δ", transform=cax.get_yaxis_transform(), fontsize=5.6, color=INK2, va="bottom")
cax.text(0.0, len(PI10) - 0.2, "● base", fontsize=5.4, color=ORANGE, va="bottom")
cax.text(0.34, len(PI10) - 0.2, "● RII", fontsize=5.4, color=BLUE, va="bottom")
FLAG = {"gpt-oss-20b", "Qwen3.8-27B", "Gemma-4-31B"}   # fail the label-free check before use (PREREG AP; docs/figs/fig_check.json, gap > 0.5 nats)
cax.set_yticks(range(len(PI10))); cax.set_yticklabels([r[0] + ("$^\\dagger$" if r[0] in FLAG else "") for r in PI10[::-1]], color=INK, fontsize=5.3)
cax.set_xlim(0, 0.82); cax.set_ylim(-0.6, len(PI10) + 0.1); cax.set_xticks([0, 0.4, 0.8]); cax.set_xticklabels(["0", ".4", ".8"], fontsize=5.3)
clean(cax, "x"); cax.spines["bottom"].set_color(GRAY_M)
A.text(5.90, 0.20, "accuracy", fontsize=5.2, color=INK2, ha="center", va="baseline")

# ------------------------------------------------------------------------------------------------ facts
A = A_full
FACTS = ["training-free", "one strength parameter", "no labels or positions", f"tested on {10 + len(NM)} models, 7B–72B",
         "runs on 100k-token contexts"]
R_ = fig.canvas.get_renderer()
items = [(A.text(0, 0.12, "✓", fontsize=6.2, color=BLUE, fontweight="bold", va="center"),
          A.text(0, 0.12, f, fontsize=5.9, color=INK, va="center")) for f in FACTS]
ws = [(c.get_window_extent(R_).width + t.get_window_extent(R_).width) / fig.dpi + 0.05 for c, t in items]
gap = (W - 0.08 - sum(ws)) / (len(ws) - 1); x = 0.04
A.plot([0.04, W - 0.04], [0.25, 0.25], color=GRID, lw=0.6)
for (c, t), w_ in zip(items, ws):
    c.set_x(x); t.set_x(x + c.get_window_extent(R_).width / fig.dpi + 0.05); x += w_ + gap
fig.savefig(os.path.join(SAVE, "paper_fig1_teaser.pdf")); plt.close(fig); print("wrote paper_fig1_teaser.pdf")

# =============================================================================================================== Fig 2: dose
# PREREG O (RESULTS O; seeds 700-709): per-stream strict accuracy (dots), mean (line), 95% bootstrap CI over streams (band).
LV = [4, 8, 16, 32, 64]
O = {"base": ([0.467, 0.104, 0.059, 0.002, 0.002], [0.302, 0.026, 0.0, 0.0, 0.0], [0.615, 0.198, 0.150, 0.007, 0.007]),
     "U": ([0.911, 0.748, 0.780, 0.500, 0.559], [0.852, 0.602, 0.726, 0.315, 0.409], [0.954, 0.852, 0.830, 0.670, 0.667])}
fig, ax = plt.subplots(figsize=(COL, 1.95))
for key, name, col, dx in (("base", "base", ORANGE, 0.94), ("U", "RII", BLUE, 1.06)):
    m, lo, hi = O[key]
    ax.fill_between(LV, lo, hi, color=col, alpha=0.14, lw=0)
    for u in LV:
        pts = D["O_pts"][key][str(u)]
        ax.scatter([u * dx * (1 + rng.uniform(-0.03, 0.03)) for _ in pts], pts, s=3.5, color=col, alpha=0.45, lw=0, zorder=2)
    ax.plot(LV, m, color=col, lw=1.5, marker="o", ms=3.8, mec="white", mew=0.8, zorder=3)
    ax.text(LV[-1] * 1.16, m[-1], name, va="center", fontsize=7, color=col, fontweight="bold")
ax.annotate("", xy=(64, 0.559), xytext=(64, 0.002), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.6, shrinkA=2, shrinkB=2))
ax.text(56, 0.28, "+0.557", ha="right", va="center", fontsize=6, color=INK2)
ax.set_xscale("log", base=2); ax.set_xticks(LV); ax.set_xticklabels([str(v) for v in LV]); ax.minorticks_off()
ax.set_xlim(3.4, 100); ax.set_ylim(-0.03, 1.02)
ax.set_xlabel("updates per key (log scale)"); ax.set_ylabel("accuracy"); clean(ax)
save(fig, "paper_fig2_dose.pdf")

# =============================================================================================================== Fig 3: FC
# (a) base -> RII per model; (b) FC-Mix, when an entity named again gets an update or an added fact.
# RESULTS I/S2, L5a, M1, N1, N (Gemma-3-27B secondary), X1, Y1; context-cluster CIs as logged.
FC = [("Qwen2.5-7B", 0.350, 0.588, 0.238, 0.195, 0.277), ("Mistral-7B", 0.208, 0.692, 0.484, 0.435, 0.526),
      ("Llama-3.1-8B*", 0.481, 0.792, 0.311, 0.266, 0.359), ("Qwen3-8B", 0.115, 0.280, 0.165, 0.142, 0.186),
      ("Gemma-3-12B", 0.854, 0.880, 0.027, -0.003, 0.060), ("Qwen2.5-14B", 0.644, 0.783, 0.139, 0.115, 0.173),
      ("Gemma-3-27B", 0.550, 0.660, 0.110, 0.090, 0.129), ("Qwen3-30B-A3B", 0.056, 0.198, 0.142, 0.100, 0.188),
      ("Llama-3.3-70B*", 0.705, 0.842, 0.138, 0.107, 0.170), ("Qwen2.5-72B", 0.774, 0.842, 0.069, 0.051, 0.097)]
FC += [(v["name"], *v["changed"]) for v in NM.values() if "changed" in v]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.15 + 0.06 * (len(FC) - 10)), gridspec_kw={"width_ratios": [1.15, 1]})
n = len(FC)
for y, (m, b, u, d, lo, hi) in enumerate(FC[::-1]):
    grad(ax, b, u, y, 2.4)
    ax.scatter([b], [y], s=16, color=ORANGE, zorder=3, edgecolors="white", linewidths=0.6)
    ax.scatter([u], [y], s=16, color=BLUE, zorder=3, edgecolors="white", linewidths=0.6)
    f = lambda v: f"{v:+.3f}".replace("-", "−")
    ax.text(1.03, y, f"{f(d)} [{f(lo)}, {f(hi)}]", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.8,
            color=INK if lo > 0 or hi < 0 else INK2)
ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in FC[::-1]], color=INK)
ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
ax.set_ylim(-0.6, n - 0.4); ax.set_xlabel("accuracy on changed facts")
ax.text(1.03, n - 0.3, "Δ [95% CI]", transform=ax.get_yaxis_transform(), fontsize=5.8, color=INK2, va="bottom")
ax.set_title("(a) Base → RII on changed facts", loc="left", color=INK, pad=12)
ax.scatter([], [], s=16, color=ORANGE, label="base"); ax.scatter([], [], s=16, color=BLUE, label="RII")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, handletextpad=0.1, columnspacing=0.8, borderaxespad=0)
clean(ax, "x")
# (b) FC-Mix (RESULTS RV-A): gain on all questions against the share of later mentions that are updates; docs/figs/fcmix.json is written by scripts/fig_mix.py
MX = json.load(open(os.path.join(OUT, "fcmix.json"))); xs = MX["p"]; m_, l_, h_ = (MX["pooled"][k] for k in ("diff", "lo", "hi"))
be = sorted(MX["break_even"][k][0] for k in ("line", "piecewise", "monotone"))
bx.axvspan(be[0], be[-1], color=INK2, alpha=0.13, lw=0)
for t_, v in MX["models"].items():
    bx.plot(xs, v["diff"], color="#a79dad", lw=0.8, marker=dict(q7="o", q14="s", m7="^", l8="D")[t_], ms=2.8, mfc="white", mew=0.7, zorder=2)
bx.fill_between(xs, l_, h_, color=BLUE, alpha=0.18, lw=0, zorder=1)
cr = MX["break_even"]["piecewise"][0]; i_ = next(i for i in range(len(xs)) if xs[i] > cr)                  # the mean curve: plum below zero, jade above
bx.plot(xs[:i_] + [cr], m_[:i_] + [0], color=ORANGE, lw=2.0, zorder=3, solid_capstyle="butt"); bx.plot([cr] + xs[i_:], [0] + m_[i_:], color=BLUE, lw=2.0, zorder=3, solid_capstyle="butt")
bx.scatter(xs, m_, s=16, color=[BLUE if v > 0 else ORANGE for v in m_], edgecolors="white", linewidths=0.6, zorder=4)
bx.axhline(0, color=INK2, lw=0.6, zorder=1)
lab = {t_: v["diff"][-1] for t_, v in MX["models"].items()}; NAME = dict(q7="Qwen2.5-7B", q14="Qwen2.5-14B", m7="Mistral-7B", l8="Llama-3.1-8B")
pos = {}; prev = -9
for t_, y in sorted([("mean", m_[-1])] + list(lab.items()), key=lambda z: z[1]): pos[t_] = prev = max(y, prev + 0.021)
for t_, y in pos.items():
    bx.text(1.03, y, "mean" if t_ == "mean" else NAME[t_], fontsize=6.0 if t_ == "mean" else 5.6, color=BLUE if t_ == "mean" else INK2, fontweight="bold" if t_ == "mean" else "normal", va="center")
bx.text(be[-1] + 0.03, 0.04, f"break-even {be[0]:.2f} to {be[-1]:.2f}", transform=bx.get_xaxis_transform(), fontsize=6.0, color=INK, ha="left", va="bottom")
bx.set_xlim(-0.03, 1.27); bx.set_xticks(xs); bx.set_xticklabels(["0", ".25", ".50", ".75", "1"])
bx.set_xlabel("share of later mentions that are updates", loc="left"); bx.set_ylabel("gain on all questions")
bx.set_title("(b) Updates mixed with added facts", loc="left", color=INK, pad=12); clean(bx, "y")
save(fig, "paper_fig3_fc.pdf")

# =============================================================================================================== Fig 4: scope
# One row per preregistered pooled test (jade: estimate and 95% CI); small open dots: the per-model or per-stratum estimates that
# make up each pool (descriptive, from the same RESULTS sections: FP per model, FP lexical twins per model, J1 per stratum, V-A1 per
# stratum, SB per model, OK per model, J2 per model from J_mh6_*.json). PI-LLM is a single model (I1).
SCOPE = [("Updated entity is named again", [
            ("PI-LLM, Qwen2.5-7B (1)", 0.715, 0.655, 0.771, []),
            ("FC-Fresh, revised facts (5)", 0.271, 0.253, 0.288, [0.255, 0.139, 0.170, 0.480, 0.309]),
            ("FC-Para, paraphrased (5)", 0.188, 0.174, 0.203, [0.142, 0.134, 0.084, 0.290, 0.293]),
            ("MemoryAgentBench (5)", 0.181, 0.125, 0.236, [0.358, 0.125, 0.189, 0.019, 0.214]),
            ("BABILong qa1, moved person (5)", 0.037, 0.019, 0.057, [0.052, 0.010, -0.021, 0.088, 0.057]),
            ("StateBench reassignment (6)", 0.033, 0.023, 0.044, [0.050, 0.008, 0.013, 0.056, 0.056, 0.011]),
            ("MemConflict chats, changed (6)", 0.039, 0.022, 0.055, [0.039, 0.029, 0.010, 0.078, 0.036, 0.039])]),
         ("Not named again, or not changed", [
            ("MemConflict chats, lasting (6)", -0.075, -0.093, -0.055, [-0.056, -0.120, -0.056, -0.112, -0.056, -0.048]),
            ("OAKS-Novel, narrative (5)", 0.003, -0.008, 0.015, [0.027, 0.007, -0.002, 0.004, -0.018]),
            ("MemoryAgentBench multi-hop (4)", 0.003, -0.018, 0.025, [-0.01, 0.05, -0.03, 0.0])])]
for _, items in SCOPE:
    for lab, d, lo, hi, pts in items:
        assert not pts or abs(mean(pts) - d) < 0.0016, (lab, mean(pts), d)    # pooled = mean of the per-unit estimates
rows, ys, heads, y = [], [], [], 0.0
for g, items in SCOPE[::-1]:
    for r in items[::-1]: rows.append(r); ys.append(y); y += 1
    heads.append((g, y - 0.15)); y += 0.85
fig, ax = plt.subplots(figsize=(COL, 3.02))
ax.axvspan(-0.14, 0, color=ORANGE_L, alpha=0.5, lw=0)
ax.axvline(0, color=INK2, lw=0.6, zorder=1)
for (lab, d, lo, hi, pts), yy in zip(rows, ys):
    ax.scatter(pts, [yy + rng.uniform(-0.22, 0.22) for _ in pts], s=7, facecolors="none", edgecolors=INK2, linewidths=0.5,
               alpha=0.8, zorder=2)
    ax.plot([lo, hi], [yy, yy], color=BLUE, lw=1.6, zorder=3, solid_capstyle="butt")
    ax.scatter([d], [yy], s=16, color=BLUE, zorder=4, edgecolors="white", linewidths=0.5)
    f = lambda v: (f"{v:+.3f}" if v < 0 else f"{v:.3f}").replace("0.", ".", 1).replace("-", "−")
    ax.text(1.03, yy, f"{f(d) if d < 0 else '+' + f(d)} [{f(lo)}, {f(hi)}]", transform=ax.get_yaxis_transform(), ha="left",
            va="center", fontsize=5.6, color=INK)
ax.set_yticks(ys + [h[1] for h in heads])
ax.set_yticklabels([r[0] for r in rows] + [h[0] for h in heads], color=INK, fontsize=6.3)
for t in ax.get_yticklabels()[len(rows):]: t.set_fontweight("bold"); t.set_fontsize(6.5)
ax.set_xlim(-0.14, 0.8); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_xticklabels(["0", ".2", ".4", ".6", ".8"])
ax.set_ylim(-0.6, y - 0.7); ax.set_xlabel("RII − base")
ax.text(1.03, heads[-1][1], "Δ [95% CI]", transform=ax.get_yaxis_transform(), fontsize=6, color=INK2, va="center")
fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, marker="o", ms=3.5, mec="white", label="pooled estimate, 95% CI"),
                    Line2D([], [], ls="", marker="o", ms=3, mfc="none", mec=INK2, mew=0.5, label="per model or length")],
           loc="outside lower center", ncol=2, frameon=False, fontsize=5.8, handlelength=1.4, columnspacing=1.0)
clean(ax, "x")
save(fig, "paper_fig4_scope.pdf")


# =============================================================================================================== bar helper
def bars(ax, groups, arms, get, pts=None, width=0.19, gap=0.02):
    k = len(arms)
    for g, key in enumerate(groups):
        for j, (lab, col, akey) in enumerate(arms):
            m, lo, hi = get(key, akey)
            x = g + (j - (k - 1) / 2) * (width + gap)
            ax.bar(x, max(m, 0.006), width=width, color=col, edgecolor="none", zorder=2, alpha=0.9)
            if pts:
                p = pts(key, akey)
                ax.scatter([x + rng.uniform(-width * 0.32, width * 0.32) for _ in p], p, s=2.2, color=INK, alpha=0.45, lw=0,
                           zorder=3)
            ax.plot([x, x], [lo, hi], color=INK, lw=0.8, zorder=4, solid_capstyle="butt")
            ax.text(x, max(hi, max(pts(key, akey)) if pts else hi) + 0.02, f"{m:.2f}".lstrip("0") if m < 1 else "1",
                    ha="center", va="bottom", fontsize=5.5, color=INK2)


# =============================================================================================================== Fig 5: baselines
MODELS_B = [("q7", "Qwen2.5-7B"), ("m7", "Mistral-7B"), ("l8", "Llama-3.1-8B*")]
ARMS_B = [("base", ORANGE, "base"), ("DoLa", AQUA, "dola"), ("H2O", YELLOW, "h2o"), ("RII", BLUE, "U")]
fig, axs = plt.subplots(1, 2, figsize=(FULL, 1.55), sharey=True)
for ax, task, ttl in zip(axs, ("fc", "pi"), ("(a) Changed facts (FC-Fresh); dots: 9 contexts",
                                            "(b) Interference (PI-LLM, 24 updates); dots: 20 streams")):
    bars(ax, [m for m, _ in MODELS_B], ARMS_B, lambda m, a: D["B"][m][a][task], pts=lambda m, a: D["B_pts"][m][a][task])
    ax.set_xticks(range(3)); ax.set_xticklabels([nm for _, nm in MODELS_B], color=INK)
    ax.set_ylim(0, 1.08); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_title(ttl, loc="left", color=INK, pad=3); clean(ax)
axs[0].set_ylabel("accuracy")
fig.legend(handles=[Patch(color=c, label=l) for l, c, _ in ARMS_B], loc="outside upper center", ncol=4, frameon=False,
           handlelength=1.0, columnspacing=1.4)
save(fig, "paper_fig5_baselines.pdf")

# =============================================================================================================== Fig 6: mechanism
# PREREG Q (RESULTS Q). (a) per-query attention of the 16 retrieval heads at the readout on stale values (x) and on the latest value
# (y), base (plum) -> RII (jade), 128 queries per model, all keys. (b) top-1 token = latest value, non-ambiguous keys, 95% CI over
# streams. Models ordered by their confirmed PI gain.
MODELS_Q = [("q7", "Qwen2.5-7B", "+0.72"), ("q14", "Qwen2.5-14B", "+0.67"), ("q3", "Qwen3-8B", "+0.55"),
            ("gm12", "Gemma-3-12B", "+0.40"), ("l8", "Llama-3.1-8B", "+0.09"), ("m7", "Mistral-7B", "+0.07")]
ARMS_Q = [("base", ORANGE, "base"), ("RII", BLUE, "U"), ("oracle, same 16 heads", AQUA, "OT"),
          ("oracle, all heads at the question", YELLOW, "OA")]
Q, QP = dict(D["Q"]), dict(D["Q_pts"])
for t, v in NM.items():
    if "Q" in v and "pi" in v: MODELS_Q.append((t, v["name"], f"{v['pi'][2]:+.2f}".replace("-", "−"))); Q[t] = v["Q"]; QP[t] = v["Q_pts"]
nq = len(MODELS_Q); fig = plt.figure(figsize=(FULL, 2.9 - (0.7 if nq > 6 else 0)))
sf = fig.subfigures(2, 1, height_ratios=[1.0, 1], hspace=0.0)
axs = sf[0].subplots(1, nq, sharex=True, sharey=True)
XM, YM = 0.5, 0.4
for ax, (m, name, g) in zip(axs, MODELS_Q):
    P = QP[m]
    ax.fill_between([0, YM], [0, YM], [YM, YM], color=BLUE_L, alpha=0.45, lw=0, zorder=0)
    ax.plot([0, YM], [0, YM], color=INK2, lw=0.5, ls=(0, (2, 2)), zorder=1)
    for bs, bl, us, ul in P:
        ax.plot([bs, us], [bl, ul], color="#c9a3d0", lw=0.25, alpha=0.45, zorder=2)
    ax.scatter([r[0] for r in P], [r[1] for r in P], s=2.5, color=ORANGE, lw=0, alpha=0.75, zorder=3)
    ax.scatter([r[2] for r in P], [r[3] for r in P], s=2.5, color=BLUE, lw=0, alpha=0.75, zorder=3)
    ax.set_title(f"{name}\nPI-LLM gain {g}" if nq == 6 else f"{name}\n{g}", fontsize=6.5 if nq == 6 else 5.4, color=INK, pad=2)
    ax.set_xlim(0, XM); ax.set_ylim(-0.01, YM); ax.set_xticks([0, 0.2, 0.4]); ax.set_yticks([0, 0.2, 0.4])
    ax.set_xticklabels(["0", ".2", ".4"]); ax.set_yticklabels(["0", ".2", ".4"]); ax.set_aspect("equal")
    for s in ax.spines.values(): s.set_color(GRID)
    ax.tick_params(length=0, pad=1.5)
axs[0].set_ylabel("attention to latest", fontsize=6.0)
sf[0].supxlabel("attention to stale values (16 retrieval heads, just before the answer)", fontsize=6.3, color=INK2)
axs[-1].text(0.02, 0.37, "latest > stale", fontsize=5.5, color=BLUE, va="top")
sf[0].suptitle("(a) Each query, base → RII", x=0.01, ha="left", fontsize=7.5, color=INK)
sf[0].legend(handles=[Line2D([], [], ls="", marker="o", ms=3, color=ORANGE, label="base"),
                      Line2D([], [], ls="", marker="o", ms=3, color=BLUE, label="RII")], loc="upper left",
             bbox_to_anchor=(0.19, 1.035), ncol=2, frameon=False, fontsize=6.3, handletextpad=0.1)
ax = sf[1].subplots()
bars(ax, [m for m, _, _ in MODELS_Q], ARMS_Q, lambda m, a: Q[m][a])
ax.set_xticks(range(len(MODELS_Q))); ax.set_xticklabels([nm for _, nm, _ in MODELS_Q], color=INK, fontsize=6.5 if nq == 6 else 5.6)
ax.set_ylim(0, 1.05); ax.set_ylabel("latest on top", fontsize=6.3); clean(ax)
ax.set_title("(b) Does the answer change?", loc="left", color=INK, pad=11)
ax.legend(handles=[Patch(color=c, label=l) for l, c, _ in ARMS_Q], loc="lower right", bbox_to_anchor=(1.0, 0.99), ncol=4,
          frameon=False, handlelength=1.0, columnspacing=1.2, borderaxespad=0, fontsize=6.2)
save(fig, "paper_fig6_mechanism.pdf")

# =============================================================================================================== Fig 7: entity names
# Development contexts (exploratory; ROLES_q7.json / ROLES_l8.json, scripts/fc_roles.py): mean frozen trace per token on each role of
# an updated fact, at its earlier mention (plum) and its latest mention (jade), for lexical updates (filled) and paraphrased
# updates (open). Log scale.
RO = D["ROLES"]
R7 = {name: {ver: {"old": tuple(RO[m][ver][k] for k in ("old_subj", "old_rel", "old_val")),
                   "new": tuple(RO[m][ver][k] for k in ("new_subj", "new_rel", "new_val"))} for ver in ("lex", "para")}
      for m, name in (("q7", "Qwen2.5-7B"), ("l8", "Llama-3.1-8B"))}
ROLES = ["subject name", "relation words", "value"]
fig, axs = plt.subplots(1, 2, figsize=(COL, 1.42), sharey=True)
for ax, (mname, d) in zip(axs, R7.items()):
    for i, role in enumerate(ROLES):
        y = len(ROLES) - 1 - i
        for ver, dy, filled in (("lex", 0.14, True), ("para", -0.14, False)):
            o, nw = d[ver]["old"][i], d[ver]["new"][i]
            grad(ax, o, nw, y + dy, 1.6)
            for v, c in ((o, ORANGE), (nw, BLUE)):
                ax.scatter([v], [y + dy], s=14, color=c if filled else "white", edgecolors=c, linewidths=0.9, zorder=3)
        if i == 0:
            r = d["lex"]["old"][0] / d["lex"]["new"][0]
            ax.text(0.03, y + 0.42, f"{r:.0f}×", fontsize=5.8, color=INK, va="center", fontweight="bold")
    ax.set_xscale("log"); ax.set_xlim(0.006, 0.6); ax.minorticks_off()
    ax.set_xticks([0.01, 0.1]); ax.set_xticklabels([".01", ".1"])
    ax.set_title(mname, fontsize=6.8, color=INK, pad=2); clean(ax, "x"); ax.set_ylim(-0.55, 2.6)
axs[0].set_yticks(range(3)); axs[0].set_yticklabels(ROLES[::-1], color=INK)
fig.supxlabel("trace per token (log scale)", fontsize=6.3, color=INK2)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, color=ORANGE, label="earlier mention"),
                    Line2D([], [], ls="", marker="o", ms=3.4, color=BLUE, label="latest mention"),
                    Line2D([], [], ls="", marker="o", ms=3.4, mfc=INK, mec=INK, label="same wording"),
                    Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=INK, label="paraphrased")],
           loc="outside upper center", ncol=4, frameon=False, fontsize=5.6, handletextpad=0.05, columnspacing=0.6)
save(fig, "paper_fig7_names.pdf")

# =============================================================================================================== Fig 8: grid (appendix)
# PREREG V-D (RESULTS V-C/V-D), Qwen2.5-7B. (a-c) heatmaps; (d) the trade-off: PI gain against static-fact cost per grid point.
BLUE_RAMP = LinearSegmentedColormap.from_list("b", JADE_RAMP[1:])
ORANGE_RAMP = LinearSegmentedColormap.from_list("o", PLUM_RAMP[1:])
TH, BE = [2, 3, 4], [40, 80, 160]
PIG = [[0.463, 0.667, 0.737], [0.378, 0.609, 0.693], [0.274, 0.391, 0.520]]
FCG = [[0.248, 0.248, 0.238], [0.226, 0.238, 0.246], [0.233, 0.252, 0.256]]
STG = [[-0.011, -0.021, -0.026], [-0.005, -0.011, -0.016], [-0.005, -0.016, -0.016]]
G7 = [("(a) PI-LLM gain", PIG, BLUE_RAMP, 0.8), ("(b) Changed facts: gain", FCG, BLUE_RAMP, 0.3),
      ("(c) Unchanged: change", STG, ORANGE_RAMP, 0.04)]
fig, axs = plt.subplots(1, 4, figsize=(FULL, 1.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
for ax, (name, M, cmap, vmax) in zip(axs, G7):
    ax.imshow([[abs(v) for v in r] for r in M], cmap=cmap, vmin=0, vmax=vmax)
    for i in range(3):
        for j in range(3):
            v = M[i][j]
            ax.text(j, i, f"{v:+.3f}".replace("-", "−"), ha="center", va="center", fontsize=6,
                    color="white" if abs(v) / vmax > 0.5 else INK)
    ax.add_patch(Rectangle((0.5, 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
    ax.set_xticks(range(3)); ax.set_xticklabels([f"β={b}" for b in BE], fontsize=6)
    ax.set_yticks(range(3)); ax.set_yticklabels([f"θ={t}" for t in TH], fontsize=6)
    ax.tick_params(length=0, pad=2); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(name, loc="left", color=INK, pad=3, fontsize=7)
ax = axs[3]
MK = {40: "o", 80: "s", 160: "D"}
for i, t in enumerate(TH):
    xs = [-STG[i][j] for j in range(3)]; ys_ = [PIG[i][j] for j in range(3)]
    ax.plot(xs, ys_, color=GRID, lw=1.0, zorder=1)
    for j, b in enumerate(BE):
        u = (t, b) == (3, 80)
        ax.scatter([xs[j]], [ys_[j]], s=26 if u else 14, marker=MK[b], color=BLUE, edgecolors=INK if u else "white",
                   linewidths=1.0 if u else 0.4, zorder=3)
    ax.annotate(f"θ={t}", (xs[-1], ys_[-1]), xytext=(4, 0), textcoords="offset points", fontsize=5.6, color=INK2, va="center")
ax.annotate("default", (0.011, 0.609), xytext=(-27, 5), textcoords="offset points", fontsize=6, fontweight="bold", color=INK)
ax.set_xlim(0, 0.032); ax.set_ylim(0.2, 0.8); ax.set_xticks([0, 0.01, 0.02, 0.03]); ax.set_xticklabels(["0", ".01", ".02", ".03"])
ax.set_xlabel("cost on unchanged facts", fontsize=6.3); ax.set_ylabel("PI-LLM gain", fontsize=6.3)
ax.legend(handles=[Line2D([], [], ls="", marker=MK[b], ms=3.5, color=BLUE, label=f"β={b}") for b in BE], loc="lower right",
          frameon=False, fontsize=5.6, handletextpad=0.1, borderaxespad=0.1)
ax.set_title("(d) Trade-off", loc="left", color=INK, pad=3, fontsize=7); clean(ax, "y")
save(fig, "paper_fig8_grid.pdf")

# =============================================================================================================== Fig 9: which update is reported
# Existing PI-LLM test answers (scripts/answer_positions.py; docs/rii.md ANSWER POSITIONS): share of answers that give the value of update
# i = 1..24, RII upward (jade) and base downward (plum); pale bar at the right: no value of this key, or no answer. Shares sum to 1.
AP = json.load(open(os.path.join(OUT, "answer_pos.json")))
MODELS_A = [("q7", "Qwen2.5-7B"), ("q14", "Qwen2.5-14B"), ("q72", "Qwen2.5-72B"), ("q3", "Qwen3-8B"), ("q30", "Qwen3-30B-A3B"), ("m7", "Mistral-7B"),
            ("l8", "Llama-3.1-8B"), ("l70", "Llama-3.3-70B"), ("gm12", "Gemma-3-12B"), ("gm27", "Gemma-3-27B")]
for t, v in NM.items():
    if "pos" in v: MODELS_A.append((t, v["name"])); AP[t] = v["pos"]
na = len(MODELS_A); nr = 1 if na <= 10 else 2; nc = -(-na // nr)
fig, axg = plt.subplots(nr, nc, figsize=(FULL, 1.5 if nr == 1 else 2.45), sharex=True, sharey=True, squeeze=False); axs = axg.flatten()
for ax in axs[na:]: ax.axis("off")
for ax, (m, name) in zip(axs, MODELS_A):
    for arm, sg, c, cl in (("rii", 1, BLUE, "#a9d9c6"), ("base", -1, ORANGE, "#dda3c6")):
        d = AP[m][arm]; x = list(range(1, 25)); assert abs(sum(d["upd"]) + d["other"] + d["none"] - 1) < 1e-9
        ax.bar(x, [sg * v for v in d["upd"]], width=0.86, color=c, lw=0, zorder=3)
        ax.bar([28], [sg * (d["other"] + d["none"])], width=2.2, color=cl, lw=0, zorder=3)
        v = d["upd"][-1]; t = f"{v:.2f}"[1:]
        if sg > 0 and v > 0.2: ax.text(22.2, v + 0.02, t, ha="right", va="top", fontsize=5.8, color=INK, zorder=4)
        else: ax.text(24.8, sg * (v + 0.03), t, ha="right", va="bottom" if sg > 0 else "top", fontsize=5.8, color=INK, zorder=4)
    ax.axhline(0, color=INK2, lw=0.5, zorder=4)
    ax.set_title(name, fontsize=6.3, color=INK, pad=2); ax.set_xlim(-0.2, 29.8); ax.set_ylim(-0.7, 0.85)
    ax.set_xticks([1, 12, 24, 28]); ax.set_xticklabels(["1", "12", "24", "×"], fontsize=5.8); ax.set_yticks([-0.5, 0, 0.5]); ax.set_yticklabels([".5", "0", ".5"])
    clean(ax)
[a_[0].set_ylabel("share of answers") for a_ in axg]
axs[0].text(2.5, 0.62, "RII ↑", fontsize=6.3, color=BLUE, fontweight="bold"); axs[0].text(8, -0.5, "base ↓", fontsize=6.3, color=ORANGE, fontweight="bold")
fig.supxlabel("update whose value the model reports (24 = latest; × = another value or no answer)", fontsize=6.5, color=INK2)
save(fig, "paper_fig9_answers.pdf")

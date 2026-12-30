"""Paper figures from preregistered results (numbers copied from docs/rii.md RESULTS I, L, M; each cited inline).
Fig 1: FC-fresh v3 conflict accuracy, base -> RII (U), per model (dumbbell). Fig 2: PI-LLM accuracy at 24 updates/key.
Palette: dataviz reference slots 1-2 (validated: CVD dE 26.6, normal 35.2; orange < 3:1 contrast -> every point is value-labeled)."""
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figs"); os.makedirs(OUT, exist_ok=True)
# (model, base, RII, CI of the difference)  — RESULTS I (I2, S2), L (L5a), M (M1), N (N1; N2 for PI), X (X1; PI secondary, seeds 1100-1109), Y (Y1, Y2: seeds 1300-1319)
FC = [("Qwen2.5-7B", 0.350, 0.588, "+0.24 [+0.20, +0.28]"), ("Mistral-7B", 0.208, 0.692, "+0.48 [+0.44, +0.53]"),
      ("Llama-3.1-8B*", 0.481, 0.792, "+0.31 [+0.27, +0.36]"), ("Qwen3-8B", 0.115, 0.280, "+0.17 [+0.14, +0.19]"),
      ("Gemma-3-12B", 0.854, 0.880, "+0.03 [−0.00, +0.06]"), ("Qwen2.5-14B", 0.644, 0.783, "+0.14 [+0.12, +0.17]"),
      ("Gemma-3-27B", 0.550, 0.660, "+0.11 [+0.09, +0.13]"), ("Qwen3-30B-A3B", 0.056, 0.198, "+0.14 [+0.10, +0.19]"),
      ("Llama-3.3-70B*‡", 0.705, 0.842, "+0.14 [+0.11, +0.17]"), ("Qwen2.5-72B‡", 0.774, 0.842, "+0.07 [+0.05, +0.10]")]
# PI strict accuracy at 24 updates (RESULTS I I1/S2, M secondary, L-1 re-run for Qwen3-8B: seeds 500-519)
PI = [("Qwen2.5-7B", 0.017, 0.733, "+0.72 [+0.66, +0.77]"), ("Mistral-7B", 0.012, 0.085, "+0.07 [+0.00, +0.16]"),
      ("Llama-3.1-8B*", 0.018, 0.110, "+0.09 [+0.04, +0.15]"), ("Qwen3-8B†", 0.171, 0.715, "+0.55 [+0.45, +0.63]"),
      ("Gemma-3-12B", 0.128, 0.526, "+0.40 [+0.17, +0.62]"),
      ("Qwen2.5-14B", 0.097, 0.763, "+0.67 [+0.62, +0.71]"),
      ("Qwen3-30B-A3B", 0.239, 0.561, "+0.32 [+0.14, +0.48]"),
      ("Llama-3.3-70B*‡", 0.196, 0.370, "+0.17 [+0.12, +0.24]"), ("Qwen2.5-72B‡", 0.457, 0.664, "+0.21 [+0.17, +0.25]")]


def dumbbell(rows, title, fname, xlabel, foot=""):
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(rows) + 1.3), dpi=200)
    for y, (m, b, u, ci) in enumerate(rows[::-1]):
        ax.plot([b, u], [y, y], color=GRID, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([b], [y], s=64, color=ORANGE, zorder=3, edgecolors="white", linewidths=2)
        ax.scatter([u], [y], s=64, color=BLUE, zorder=3, edgecolors="white", linewidths=2)
        lo, hi = (b, u) if b <= u else (u, b)
        ax.text(lo - 0.015, y, f"{lo:.2f}", ha="right", va="center", fontsize=8, color=INK2)
        ax.text(hi + 0.015, y, f"{hi:.2f}", ha="left", va="center", fontsize=8, color=INK2)
        ax.text(1.10, y, ci, ha="left", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9, color=INK)
    ax.set_xlim(-0.08, 1.08); ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.text(1.10, len(rows) - 0.35, "Δ [95% CI]", fontsize=8, color=INK2, ha="left")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
    ax.scatter([], [], s=64, color=ORANGE, label="base"); ax.scatter([], [], s=64, color=BLUE, label="RII (U)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
    ax.set_title(title, fontsize=10, color=INK, pad=24, loc="left")
    ax.text(-0.25, -0.13, "* Llama: U without sink co-inhibition (U′). Held-out data; preregistered; CI: cluster/paired bootstrap." + foot,
            transform=ax.transAxes, va="top", fontsize=7, color=INK2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), bbox_inches="tight"); plt.close(fig)


dumbbell(FC, "Revised-fact QA (FC-fresh v3, conflict questions)", "fig1_fc_conflict.png", "accuracy",
         foot="\n‡ Llama-3.3-70B, Qwen2.5-72B: AWQ 4-bit weights, split over 2 GPUs.")
dumbbell(PI, "Proactive interference (PI-LLM, 46 keys × 24 updates, strict)", "fig2_pi.png", "accuracy",
         foot="\n† Qwen3-8B: re-run after Deviation L-1 (non-thinking template), 20 seeds. ‡ AWQ 4-bit; Llama-3.3-70B: 10 seeds (secondary); Qwen2.5-72B: 20 seeds.")

# Fig 3: PREREG O dose-response, Qwen2.5-7B, seeds 700-709 (per-level mean, 95% seed-bootstrap CI; RESULTS O)
LV = [4, 8, 16, 32, 64]
O = {"base": ([0.467, 0.104, 0.059, 0.002, 0.002], [0.302, 0.026, 0.0, 0.0, 0.0], [0.615, 0.198, 0.150, 0.007, 0.007]),
     "RII (U)": ([0.911, 0.748, 0.780, 0.500, 0.559], [0.852, 0.602, 0.726, 0.315, 0.409], [0.954, 0.852, 0.830, 0.670, 0.667])}
fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
for name, col in (("base", ORANGE), ("RII (U)", BLUE)):
    m, lo, hi = O[name]
    ax.fill_between(LV, lo, hi, color=col, alpha=0.15, lw=0)
    ax.plot(LV, m, color=col, lw=2, marker="o", ms=7, mec="white", mew=2)
    for x, y in zip(LV, m):
        ax.text(x, y + 0.045, f"{y:.2f}", ha="center", fontsize=8, color=INK2)
    ax.text(LV[-1] * 1.12, m[-1], name, va="center", fontsize=9, color=INK)
ax.set_xscale("log", base=2); ax.set_xticks(LV); ax.set_xticklabels([str(v) for v in LV])
ax.set_xlim(3.4, 100); ax.set_ylim(-0.03, 1.03)
ax.set_xlabel("updates per key (log scale)", fontsize=9, color=INK2); ax.set_ylabel("strict accuracy", fontsize=9, color=INK2)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
ax.set_title("PI dose-response (Qwen2.5-7B, 46 keys, fresh seeds 700–709)", fontsize=10, color=INK, loc="left")
fig.text(0.01, 0.005, "Preregistered (O). Bands: 95% bootstrap CI over 10 seeds. O1, O3 pass; O2 (smaller decay slope) fails.",
         fontsize=7, color=INK2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_pi_dose.png"), bbox_inches="tight"); plt.close(fig)

# Fig 4: attention probe (DEV seeds 0-4, Qwen2.5-7B, 24 updates, 230 key queries) — illustration, not a confirmatory result
P4 = [("on the latest value", 0.010, 0.144), ("on all stale values", 0.374, 0.106)]
fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=200)
w = 0.36
for i, (lab, b, u) in enumerate(P4):
    for dx, v, col in ((-w / 2 - 0.01, b, ORANGE), (w / 2 + 0.01, u, BLUE)):
        ax.bar(i + dx, v, width=w, color=col, edgecolor="white", linewidth=2)
        ax.text(i + dx, v + 0.01, f"{v:.3f}", ha="center", fontsize=8, color=INK2)
ax.set_xticks([0, 1]); ax.set_xticklabels([r[0] for r in P4], fontsize=9, color=INK)
ax.set_ylabel("attention mass of the 16 retrieval heads", fontsize=8, color=INK2); ax.set_ylim(0, 0.45)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE, label="base"), Patch(color=BLUE, label="RII (U)")], loc="upper right", frameon=False, fontsize=9)
ax.set_title("Where retrieval heads look when asked for a key's current value", fontsize=10, color=INK, loc="left")
fig.text(0.01, 0.005, "Development seeds (illustration, not preregistered). Latest > stale in 0/230 queries (base) vs 169/230 (RII).",
         fontsize=7, color=INK2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_probe.png"), bbox_inches="tight"); plt.close(fig)
print("wrote", OUT)

# Fig 5: PREREG Q (fresh seeds 800-807, 128 teacher-forced queries per model, non-ambiguous keys): share of readouts whose top-1
# token is the latest value. Models ordered by their confirmed PI gain (RESULTS I, L-1, M). Oracle arms use true positions.
AQUA, YELLOW = "#00b894", "#f2a600"   # validated with base/RII colors: CVD dE >= 10.8, normal >= 23.0; contrast < 3:1 -> labels
Q5 = [("Qwen2.5-7B\nPI +0.72", 0.025, 0.275, 0.308, 0.692), ("Qwen2.5-14B\nPI +0.67", 0.033, 0.500, 0.542, 0.925),
      ("Qwen3-8B\nPI +0.55", 0.000, 0.142, 0.133, 0.742), ("Gemma-3-12B\nPI +0.40", 0.138, 0.211, 0.333, 0.780),
      ("Llama-3.1-8B\nPI +0.09", 0.000, 0.008, 0.000, 0.283), ("Mistral-7B\nPI +0.07", 0.000, 0.017, 0.009, 0.162)]
ARMS5 = [("base", ORANGE), ("RII (U)", BLUE), ("oracle trace, same 16 heads (OT)", AQUA), ("oracle, all heads, query rows (OA)", YELLOW)]
fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=200)
w = 0.2
for i, row in enumerate(Q5):
    for j, (lab, col) in enumerate(ARMS5):
        x = i + (j - 1.5) * (w + 0.015); v = row[1 + j]
        ax.bar(x, max(v, 0.004), width=w, color=col, edgecolor="white", linewidth=1)
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=6, color=INK2, rotation=90, va="bottom")
ax.set_xticks(range(len(Q5))); ax.set_xticklabels([r[0] for r in Q5], fontsize=8, color=INK)
ax.set_ylabel("top-1 = latest value", fontsize=8, color=INK2); ax.set_ylim(0, 1.12)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
ax.legend(handles=[Patch(color=c, label=l) for l, c in ARMS5], loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4, frameon=False, fontsize=7)
ax.set_title("RII reaches the same-head oracle; where RII fails, that oracle fails too", fontsize=10, color=INK, loc="left", pad=26)
ax.text(0, -0.2, "Preregistered (Q), fresh PI seeds 800–807, 128 queries/model, 24 updates/key. Oracle arms mask stale values at true positions.",
        transform=ax.transAxes, fontsize=7, color=INK2, va="top")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_oracle.png"), bbox_inches="tight"); plt.close(fig)

# Fig 6: PREREG V-B (random-target control; FC v3 test3 conflict, PI seeds 900-909). base -> random targets (same heads, rows,
# mass, sinks; permuted targets) -> RII (U). Numbers: docs/rii.md RESULTS V-B. Colors: validated set (base, RII, YELLOW).
V6 = [("PI\nQwen2.5-7B", 0.022, 0.196, 0.630), ("PI\nQwen2.5-14B", 0.143, 0.183, 0.633),
      ("FC conflict\nQwen2.5-7B", 0.350, 0.451, 0.588), ("FC conflict\nMistral-7B", 0.208, 0.533, 0.692)]
ARMS6 = [("base", ORANGE), ("random targets (same mass)", YELLOW), ("RII (U)", BLUE)]
fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=200); w = 0.26
for i, row in enumerate(V6):
    for j, (lab, col) in enumerate(ARMS6):
        x = i + (j - 1) * (w + 0.02); v = row[1 + j]
        ax.bar(x, max(v, 0.004), width=w, color=col, edgecolor="white", linewidth=2)
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=7, color=INK2)
ax.set_xticks(range(len(V6))); ax.set_xticklabels([r[0] for r in V6], fontsize=8, color=INK)
ax.set_ylabel("accuracy", fontsize=8, color=INK2); ax.set_ylim(0, 0.82)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
ax.legend(handles=[Patch(color=c, label=l) for l, c in ARMS6], loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=8)
ax.set_title("Where the inhibition lands matters", fontsize=10, color=INK, loc="left", pad=22)
ax.text(0, -0.2, "Preregistered (V-B). RII − random targets: PI +0.44 [+0.35, +0.53], FC +0.15 [+0.11, +0.18]. On FC, random targets already "
        "give 59% of RII's gain.", transform=ax.transAxes, fontsize=7, color=INK2, va="top")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig6_targets.png"), bbox_inches="tight"); plt.close(fig)

# Fig 7: PREREG V-D robustness grid (Qwen2.5-7B): gain over base for ci threshold x beta. U = (3 nats, 80), outlined.
# Sequential blue ramp (dataviz reference steps 100-700). Numbers: docs/rii.md RESULTS V-C/V-D.
from matplotlib.colors import LinearSegmentedColormap
RAMP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
TH, BE = [2, 3, 4], [40, 80, 160]
G7 = {"PI (seeds 900–909)": [[0.463, 0.667, 0.737], [0.378, 0.609, 0.693], [0.274, 0.391, 0.520]],
      "FC v3 conflict": [[0.248, 0.248, 0.238], [0.226, 0.238, 0.246], [0.233, 0.252, 0.256]],
      "FC static cost": [[-0.011, -0.021, -0.026], [-0.005, -0.011, -0.016], [-0.005, -0.016, -0.016]]}
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2), dpi=200)
for ax, (name, M) in zip(axs, G7.items()):
    vmax = 0.8 if name.startswith("PI") else (0.3 if "conflict" in name else 0.03)
    Z = [[abs(v) for v in r] for r in M]
    ax.imshow(Z, cmap=RAMP, vmin=0, vmax=vmax)
    for i in range(3):
        for j in range(3):
            v = M[i][j]; dark = abs(v) / vmax > 0.55
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8, color="white" if dark else INK)
    ax.add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False, ec=ORANGE, lw=2.5))
    ax.set_xticks(range(3)); ax.set_xticklabels([f"β={b}" for b in BE], fontsize=8, color=INK2)
    ax.set_yticks(range(3)); ax.set_yticklabels([f"θ={t} nats" for t in TH], fontsize=8, color=INK2)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(name + (" (shade = |Δ|)" if "cost" in name else ""), fontsize=9, color=INK, loc="left")
fig.suptitle("RII is not a knife-edge: all 8 neighbours of U (outlined) pass on PI and FC", fontsize=10, color=INK, x=0.01, ha="left")
fig.text(0.01, -0.02, "Preregistered (V-D), Qwen2.5-7B, gain over base. Every neighbour has 95% CI lower bound > 0 on both tasks; "
         "larger β buys PI gain at a static-fact cost.", fontsize=7, color=INK2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig7_grid.png"), bbox_inches="tight"); plt.close(fig)
print("wrote fig6, fig7")

# Fig 8: PREREG B — published training-free baselines vs RII (RESULTS B; FC v3 test3 conflict, PI seeds 1200-1219 strict).
# Bars in order base, DoLa*, H2O*, U (validated adjacent order: orange/aqua/yellow/blue, light mode, all checks pass; contrast < 3:1
# for three slots -> every bar is value-labeled). Settings per model chosen on dev (b_select.py).
AQUA, YELLOW = "#00b894", "#f2a600"
B_FC = {"Qwen2.5-7B": (0.350, 0.352, 0.347, 0.588), "Mistral-7B": (0.208, 0.205, 0.118, 0.692), "Llama-3.1-8B*": (0.481, 0.502, 0.437, 0.792)}
B_PI = {"Qwen2.5-7B": (0.000, 0.015, 0.000, 0.621), "Mistral-7B": (0.000, 0.000, 0.014, 0.118), "Llama-3.1-8B*": (0.020, 0.017, 0.021, 0.067)}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200, sharey=True)
names, cols = ["base", "DoLa*", "H2O*", "RII (U)"], [ORANGE, AQUA, YELLOW, BLUE]
for ax, (D, ttl) in zip(axes, [(B_FC, "Revised-fact QA (FC v3, conflict)"), (B_PI, "Proactive interference (PI-LLM, 24 updates)")]):
    for g, (mname, vals) in enumerate(D.items()):
        for i, v in enumerate(vals):
            x = g + (i - 1.5) * 0.2
            ax.bar(x, v, width=0.18, color=cols[i], edgecolor="white", linewidth=2, zorder=2)
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(range(len(D))); ax.set_xticklabels(list(D), fontsize=8.5, color=INK); ax.set_ylim(0, 1.0)
    ax.set_title(ttl, fontsize=9.5, color=INK, loc="left"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
axes[0].set_ylabel("accuracy", fontsize=9, color=INK2)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in cols], names, loc="upper center", ncol=4, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 1.04))
fig.text(0.01, -0.04, "* Llama: U'. Baseline settings chosen per model on dev data (H2O budget 50/20/80 %; DoLa high/high/low). "
         "Pooled U − H2O*: FC +0.39 [+0.36, +0.42], PI +0.26 [+0.21, +0.31]; U − DoLa*: FC +0.34 [+0.31, +0.36], PI +0.26 [+0.21, +0.31].",
         fontsize=6.5, color=INK2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig8_baselines.png"), bbox_inches="tight"); plt.close(fig); print("wrote fig8")

# Fig 0 (teaser schematic): attention of the 16 retrieval heads from the readout to stale vs latest values. Shares are the
# development-seed illustration (docs/rii.md "Mechanism probe", Fig 4 data; not preregistered): base stale 0.374 / latest 0.010;
# RII 0.106 / 0.144 (Qwen2.5-7B, 230 queries).
from matplotlib.patches import FancyArrowPatch
fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.2), dpi=200)
toks = [("apple: red", "s"), ("pear: tan", None), ("apple: green", "s"), ("fig: ripe", None), ("apple: blue", "l"), ("…", None),
        ("The current value of apple is", "q")]
xs = [0.00, 0.13, 0.24, 0.39, 0.50, 0.63, 0.68]
for ax, (ttl, st, la, ans) in zip(axes, [("Base model", 0.374, 0.010, "red  ✗ (stale)"),
                                         ("With RII: what the repeated cue retrieved before is inhibited", 0.106, 0.144, "blue  ✓")]):
    ax.set_xlim(0, 1.15); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.0, 0.97, ttl, fontsize=8.5, color=INK, va="top")
    ax.text(1.15, 0.97, f"attention: stale {st:.2f} · latest {la:.2f}", fontsize=7.5, color=INK2, va="top", ha="right")
    for (t, kind), x in zip(toks, xs):
        c = ORANGE if kind == "s" else BLUE if kind == "l" else INK
        ax.text(x, 0.08, t, fontsize=7.5, color=c, fontweight="bold" if kind in ("s", "l") else None)
    ax.text(0.985, 0.08, "→ " + ans, fontsize=7.5, color=ORANGE if "✗" in ans else BLUE, fontweight="bold")
    q = (0.83, 0.24)
    for (t, kind), x in zip(toks, xs):
        if kind not in ("s", "l"): continue
        w = (st / 2 if kind == "s" else la)          # the two stale values share the stale mass equally (schematic)
        ax.add_patch(FancyArrowPatch(q, (x + 0.05, 0.24), connectionstyle="arc3,rad=0.16", arrowstyle="-|>", mutation_scale=7,
                                     lw=0.6 + 16 * w, color=ORANGE if kind == "s" else BLUE, alpha=0.9, zorder=2))
fig.text(0.0, 0.0, "Arc width: share of the 16 retrieval heads' attention at the readout (Qwen2.5-7B, PI development seeds, 230 queries; "
         "stale mass split evenly between the two old values for display).", fontsize=6.3, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, "fig0_schematic.png"), bbox_inches="tight"); plt.close(fig); print("wrote fig0")

# Fig 9: scope. U − base with preregistered 95% CI per benchmark (single series). Grouping is our post-hoc reading (paper §Mechanism):
# sources RESULTS I (I1), FP (FP1; lexical twins = FP secondary), J (J1, J2), V-A (V-A1), SB (SB1), OK (OK1).
SCOPE = [("Updated entity is named again", [
            ("PI-LLM, 24 updates (Qwen2.5-7B)", 0.715, 0.655, 0.771),
            ("FC-fresh, lexical updates (5 models)†", 0.271, 0.253, 0.288),
            ("FC-para, paraphrased updates (5 models)", 0.188, 0.174, 0.203),
            ("MemoryAgentBench conflict, official (5 strata)", 0.181, 0.125, 0.236),
            ("BABILong qa1, moved person (5 strata)", 0.037, 0.019, 0.057),
            ("StateBench reassignment (6 models)", 0.033, 0.023, 0.044)]),
         ("Boundaries", [
            ("OAKS-Novel, narrative state change (5 models)", 0.003, -0.008, 0.015),
            ("MemoryAgentBench multi-hop (4 models; base at floor)", 0.003, -0.018, 0.025)])]
rows, ys, heads, y = [], [], [], 0.0
for g, items in SCOPE[::-1]:
    for r in items[::-1]: rows.append(r); ys.append(y); y += 1
    heads.append((g, y - 0.25)); y += 0.9
fig, ax = plt.subplots(figsize=(7.2, 0.3 * y + 0.8), dpi=200)
fig.subplots_adjust(left=0.43, right=0.76, top=0.97, bottom=0.55 / (0.3 * y + 0.8))
ax.axvline(0, color=INK2, lw=0.8, zorder=1)
for (lab, d, lo, hi), yy in zip(rows, ys):
    ax.plot([lo, hi], [yy, yy], color=BLUE, lw=2, zorder=2, solid_capstyle="round")
    ax.scatter([d], [yy], s=56, color=BLUE, zorder=3, edgecolors="white", linewidths=1.5)
    ax.text(1.04, yy, f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]".replace("-", "\u2212"), transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=7.5, color=INK)
for g, yy in heads: ax.text(-1.24, yy, g, transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8, color=INK, fontweight="bold")
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5, color=INK)
ax.set_xlim(-0.06, 0.8); ax.set_ylim(-0.6, y - 0.6); ax.set_xlabel("RII \u2212 base accuracy", fontsize=8, color=INK2)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); ax.tick_params(axis="x", labelsize=7.5)
ax.text(1.04, y - 0.85, "\u0394 [95% CI]", transform=ax.get_yaxis_transform(), fontsize=7.5, color=INK2, ha="left")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
fig.text(0.01, 0.005, "Held-out data; preregistered primary tests except \u2020 (secondary of PREREG FP). Grouping is our reading (\u00a7Mechanism).",
         va="bottom", fontsize=6.5, color=INK2)
fig.savefig(os.path.join(OUT, "fig9_scope.png"), bbox_inches="tight"); plt.close(fig); print("wrote fig9")

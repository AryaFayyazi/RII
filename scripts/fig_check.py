"""Applicability check (PREREG AP, AP3): can one tell beforehand, without labels, on which models RII works? MEASURED.
Left: gain on PI-LLM (RII - base, 95% bootstrap over streams) against the extra surprisal of the study text on the user turn (CS1_TAG.json, mean over texts; own-turn rereading by the same model).
Right: share of the current and of the outdated PI values that the gate marks (at least 1 nat of inhibition). Dashed: limits fixed before the nine models of AP were measured (0.5 nats, 0.15).
Models without a PI-LLM test file are left out and named. Usage: python scripts/fig_check.py [RESULTS_DIR]   (writes docs/figs/paper_fig_check.pdf and fig_check.json)"""
import json, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else "/path/to/results/rii"; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "docs", "figs")
JADE, PLUM, INK, INK2, GRID = "#12936f", "#93246f", "#1c1620", "#574f5c", "#ebe6ed"; OLD = ("g:ci30d4+frz+csk4:80:src:q", "g:ci30d4+frz:80:src:q")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": .6, "pdf.fonttype": 42, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
M = {"q7": ("Qwen2.5-7B", "I_pi_q7_a I_pi_q7_b"), "q14": ("Qwen2.5-14B", "I_pi_q14"), "q72": ("Qwen2.5-72B", "Y_pi_q72"), "q3": ("Qwen3-8B", "L_pi_q3fix"), "q30": ("Qwen3-30B", "N_pi_q30"), "m7": ("Mistral-7B", "I_pi_m7"), "l8": ("Llama-3.1-8B", "I_pi_l8"),
     "l70": ("Llama-3.3-70B", "X_pi_l70"), "gm12": ("Gemma-3-12B", "M_pi_gm12"), "gm27": ("Gemma-3-27B", "T1_pi_gm27"), "muse30": ("Muse-30B", "S_pi_muse30"), "oss20": ("gpt-oss-20b", "PF_pi_oss20"), "q38": ("Qwen3.8-27B", "NW_pi_q38"), "gm4": ("Gemma-4-31B", "NW_pi_gm4")}
D = {}
for t, (n, fs) in M.items():
    if not all(os.path.exists(f"{R}/{f}.json") for f in fs.split()): print("left out, no PI-LLM test yet:", n); continue
    c = json.load(open(f"{R}/CS1_{t}.json")); s = c["surprisal"]; gap = float(np.mean([a[0] - b[0] for a, b in zip(s["model"], s["asst"])])); mk = [float(np.mean(np.array(c[f"PI {k} values|model"]) >= 1)) for k in ("latest", "outdated")]
    P = {}; [P.setdefault(r["arm"], {}).__setitem__(r["seed"], r["acc"]) for f in fs.split() for r in json.load(open(f"{R}/{f}.json"))["rows"]]; u = next(a for a in P if a in OLD); assert P[u].keys() == P["base"].keys() and len(P[u]) in (10, 20), t
    d = np.array([P[u][k] - P["base"][k] for k in sorted(P[u])]); b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); D[t] = dict(name=n, gap=gap, latest=mk[0], outdated=mk[1], gain=float(d.mean()), ci=[float(x) for x in np.quantile(b, [.025, .975])])
    print(f"{n:14s} gap {gap:+.2f}  latest {mk[0]:.3f} outdated {mk[1]:.3f}  PI gain {d.mean():+.3f} [{D[t]['ci'][0]:+.3f}, {D[t]['ci'][1]:+.3f}]")
json.dump(D, open(f"{OUT}/fig_check.json", "w"), indent=1); ok = lambda v: v["gap"] <= .5
fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.42)); a.set_xscale("symlog", linthresh=.3, linscale=1.6)
a.axvspan(-.1, .5, color=JADE, alpha=.07, lw=0); a.axvline(.5, color=INK2, lw=.8, ls=(0, (3, 2))); a.axhline(0, color=INK2, lw=.6)
for t, v in D.items():
    c, k = (JADE, "o") if ok(v) else (PLUM, "D"); a.plot([v["gap"]] * 2, v["ci"], color=c, lw=.8, alpha=.55, zorder=2); a.plot(v["gap"], v["gain"], k, color=c, ms=5 if k == "o" else 4.4, mec="white", mew=.6, zorder=3)
    if not ok(v): a.annotate(v["name"], (v["gap"], dict(oss20=v["ci"][1], q38=v["ci"][0], gm4=v["ci"][1])[t]), xytext=(0, -3) if t == "q38" else (0, 3), textcoords="offset points", ha="center", va="top" if t == "q38" else "bottom", fontsize=6.3, color=INK)
a.set_xlim(-.1, 16); a.set_ylim(-.36, .82); a.set_xticks([0, .25, .5, 1, 2, 5, 10]); a.set_xticklabels(["0", "0.25", "0.5", "1", "2", "5", "10"]); a.minorticks_off(); a.set_xlabel("extra surprisal in the user's turn (nats per token)"); a.set_ylabel("gain of RII on PI-LLM"); a.text(.64, .97, "RII recommended", transform=a.transAxes, va="top", ha="right", fontsize=6.5, color=JADE, fontweight="bold")
T = sorted(D, key=lambda t: (D[t]["latest"], D[t]["name"])); y = np.arange(len(T))[::-1]
b.axvline(.15, color=INK2, lw=.8, ls=(0, (3, 2)))
for i, t in zip(y, T): v = D[t]; c = JADE if ok(v) else PLUM; b.plot([v["latest"], v["outdated"]], [i, i], color=c, lw=1.6, alpha=.25, zorder=1, solid_capstyle="round"); b.plot(v["outdated"], i, "o", ms=4.2, mfc="white", mec=c, mew=1, zorder=2); b.plot(v["latest"], i, "o", ms=4.6, color=c, mec="white", mew=.5, zorder=3)
b.set_yticks(y); b.set_yticklabels([D[t]["name"] for t in T]); b.set_xlim(-.03, 1.04); b.set_xlabel("share of values inhibited"); b.legend([plt.Line2D([], [], marker="o", ls="", ms=4.6, color=INK2, mec="white"), plt.Line2D([], [], marker="o", ls="", ms=4.2, mfc="white", mec=INK2)], ["current value", "outdated values"], frameon=False, fontsize=6.3, loc="lower center", bbox_to_anchor=(.5, .99), ncol=2, handletextpad=.1, columnspacing=1)
for ax in (a, b):
    ax.tick_params(length=0, pad=2); ax.grid(axis="y" if ax is a else "x", color=GRID, lw=.6); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]
for ax, l in ((a, "a"), (b, "b")): ax.text(-.13 if ax is a else -.38, 1.05, l, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
fig.savefig(f"{OUT}/paper_fig_check.pdf", bbox_inches="tight", pad_inches=.02); fig.savefig(os.path.join(os.environ.get("PREV", OUT), "paper_fig_check.png"), dpi=200, bbox_inches="tight")
# Column version for the main text (panel a only): docs/figs/paper_fig_check_col.pdf. Same data as above.
fig, a = plt.subplots(figsize=(3.25, 1.58)); a.set_xscale("symlog", linthresh=.3, linscale=1.6)
a.axvspan(-.1, .5, color=JADE, alpha=.07, lw=0); a.axvline(.5, color=INK2, lw=.8, ls=(0, (3, 2))); a.axhline(0, color=INK2, lw=.6)
for t, v in D.items():
    c, k = (JADE, "o") if ok(v) else (PLUM, "D"); ns = v["ci"][0] <= 0 <= v["ci"][1]; a.plot([v["gap"]] * 2, v["ci"], color=c, lw=.8, alpha=.55, zorder=2)
    a.plot(v["gap"], v["gain"], k, ms=4.6 if k == "o" else 4.2, mfc="white" if ns else c, mec=c if ns else "white", mew=1 if ns else .6, zorder=3)
LAB = dict(oss20=("gpt-oss-20b", "ci1", (0, 2.5), "bottom"), gm4=("Gemma-4-31B", "ci1", (0, 2.5), "bottom"), q38=("Qwen3.8-27B", "ci0", (0, -2.5), "top"), muse30=("Muse-Glimmer-30B", "ci0", (0, -2.5), "top"))
for t, (n, w, off, va) in LAB.items():
    if t not in D: continue
    v = D[t]; yv = dict(ci0=v["ci"][0], ci1=v["ci"][1], gain=v["gain"])[w]
    a.annotate(n, (v["gap"], yv), xytext=off, textcoords="offset points", ha="center", va=va, fontsize=5.6, color=INK)
a.set_xlim(-.1, 16); a.set_ylim(-.36, .84); a.set_xticks([0, .25, .5, 1, 2, 5, 10]); a.set_xticklabels(["0", "0.25", "0.5", "1", "2", "5", "10"]); a.minorticks_off()
a.set_xlabel("extra surprisal of the user's text in the user turn (nats)", fontsize=6.3); a.set_ylabel("gain on PI-LLM", fontsize=6.5)
a.text(.47, .97, "check passed", transform=a.transAxes, va="top", ha="right", fontsize=6.2, color=JADE, fontweight="bold"); a.text(.985, .97, "check failed", transform=a.transAxes, va="top", ha="right", fontsize=6.2, color=PLUM, fontweight="bold")
a.tick_params(length=0, pad=2, labelsize=6); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ("top", "right", "left")]
fig.savefig(f"{OUT}/paper_fig_check_col.pdf", bbox_inches="tight", pad_inches=.02); fig.savefig(os.path.join(os.environ.get("PREV", OUT), "paper_fig_check_col.png"), dpi=250, bbox_inches="tight")

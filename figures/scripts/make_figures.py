"""Custom figures for the ICAPS-27 paper with one colour and one marker per reader throughout.

    uv run --project <academic-viz> python -I make_figures.py <figures/data dir> <out dir>

Reads only the data files in figures/data (each is checked against the stored results by
check_e2.py or check_split.py); types no value. Fonts: LaTeX with T1 + newtxtext, as the AAAI-27
kit; all text 9 pt; strokes at least 0.6 pt. Widths: AAAI column 238.5 bp, full 504 bp.
Figures: fig_primary (rule minus keep, always-hold, confirm-and-wait), fig_sensitivity (rule minus
always-hold over staleness and arrival), fig_lr (likelihood ratio of a missing reading by cause).
"""
import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
BP = 1 / 72  # inches per big point
COL, FULL = 238.5 * BP, 504 * BP

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.6, "lines.linewidth": 0.9, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})

# One colour and one marker per reader (Okabe-Ito), the same in every figure.
READERS = ["Llama 3.1 8B", "Phi-4 14B", "Qwen2.5 7B", "Laya"]
STYLE = {"Llama 3.1 8B": ("#0072B2", "o"), "Phi-4 14B": ("#D55E00", "s"),
         "Qwen2.5 7B": ("#009E73", "^"), "Laya": ("#CC79A7", "D"),
         "Haiku 5.5": ("#8a8a8a", "v"), "Sonnet 5.5": ("#5f5f5f", "<"), "Opus 5.5": ("#333333", ">")}
HOSTED = ["Haiku 5.5", "Sonnet 5.5", "Opus 5.5"]
ZERO = dict(color="#4d4d4d", lw=0.8, ls=(0, (4, 2.5)), zorder=1)


def rows(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def dot(ax, x, y, lo, hi, reader, filled=True, size=5.0):
    c, m = STYLE[reader]
    ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt=m, ms=size, color=c, ecolor=c,
                mfc=c if filled else "white", mec=c, mew=1.0, elinewidth=1.4, capsize=0, alpha=1.0, zorder=3)


def fmt(v):
    if abs(v) < 5e-4:
        return "0.000"
    s = f"{v:+.3f}".replace("+", "+").replace("-", "$-$")
    return s.replace("+", "$+$")


# ---- Figure: rule minus keep / always-hold / confirm-and-wait at the primary setting ----------
# Four study readers, then the three hosted models (extra analysis) below a rule, in grey.
panels = [("primary_keep.csv", "(a) Against keep, the usual pipeline"),
          ("primary_always_hold.csv", "(b) Against always-hold"),
          ("primary_confirm_wait.csv", "(c) Against confirm-and-wait")]
fig, axes = plt.subplots(3, 1, figsize=(COL, 298 * BP))
ypos = {rd: -i for i, rd in enumerate(READERS)}
ypos.update({rd: -(4.7 + i) for i, rd in enumerate(HOSTED)})
for ax, (fname, title) in zip(axes, panels):
    data = {r["reader"]: r for r in rows(fname)}
    for rd in READERS + [h for h in HOSTED if h in data]:
        r = data[rd]
        v, lo, hi = float(r["diff"]), float(r["lo"]), float(r["hi"])
        dot(ax, v, ypos[rd], lo, hi, rd, size=4.4 if rd in HOSTED else 5.0)
        ax.text(1.02, ypos[rd], fmt(v), transform=ax.get_yaxis_transform(), va="center", ha="left",
                color="#555555" if rd in HOSTED else "black")
    ax.axvline(0, **ZERO)
    ax.axhline(-3.85, color="#bdbdbd", lw=0.6)
    names = READERS + HOSTED
    ax.set_yticks([ypos[n] for n in names], names)
    for lab in ax.get_yticklabels():
        if lab.get_text() in HOSTED:
            lab.set_color("#555555")
    ax.set_ylim(-7.3, 0.6)
    ax.set_title(title, loc="left", pad=3)
    ax.tick_params(axis="y", length=0)
axes[-1].set_xlabel("Rule minus comparator (expected loss); value at right")
fig.subplots_adjust(left=0.30, right=0.83, top=0.96, bottom=0.09, hspace=0.55)
fig.savefig(OUT / "fig_primary.pdf")
plt.close(fig)

# ---- Figure: rule minus always-hold over staleness (rows) and arrival (fill), one panel per reader ---
short = {"Llama 3.1 8B": "llama", "Phi-4 14B": "phi4", "Qwen2.5 7B": "qwen", "Laya": "laya"}
stale = ["Stale 0", "Stale 0.2", "Stale 0.5"]
fig, axes = plt.subplots(1, 4, figsize=(FULL, 168 * BP), sharex=True, sharey=True)
for ax, rd in zip(axes, READERS):
    data = {(r["staleness"], r["arrival"]): r for r in rows(f"sens_hold_{short[rd]}.csv")}
    for i, s in enumerate(stale):
        for off, arr, filled in ((0.16, "Arrival 0.2", False), (-0.16, "Arrival 0.5", True)):
            r = data[(s, arr)]
            dot(ax, float(r["diff"]), -i + off, float(r["lo"]), float(r["hi"]), rd, filled=filled)
    ax.axvline(0, **ZERO)
    ax.set_title(rd, loc="left", pad=3, color=STYLE[rd][0])
    ax.set_yticks([0, -1, -2], ["Staleness 0", "Staleness 0.2", "Staleness 0.5"])
    ax.set_ylim(-2.55, 0.55)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Rule minus always-hold")
handles = [Line2D([], [], marker="o", ls="", color="#555555", mfc="white", mew=0.9, ms=4.2, label="arrival 0.2 per period (open)"),
           Line2D([], [], marker="o", ls="", color="#555555", mew=0.9, ms=4.2, label="arrival 0.5 per period (filled)")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.02), handletextpad=0.3)
fig.subplots_adjust(left=0.115, right=0.99, top=0.88, bottom=0.34, wspace=0.12)
fig.savefig(OUT / "fig_sensitivity.pdf")
plt.close(fig)

# ---- Figure: likelihood ratio of a missing reading, by reader and (exploratory) cause ------------
# Each row: the ratio with its 95% interval, and at the right the counts it rests on
# (missing readings of that kind on change / quiet test notices).
lr = {(r["reader"], r["kind"]): r for r in rows("lr_by_cause.csv")}
kinds = [("All missing readings (study)", "all, study", True),
         ("Explicit abstentions (exploratory)", "abstentions", False),
         ("Refused readings (exploratory)", "refused", False)]
fig, ax = plt.subplots(figsize=(COL, 188 * BP))
ticks, labels, y = [], [], 0.0
for rd in READERS:
    present = [k for k in kinds if (rd, k[0]) in lr]
    ax.text(-0.02, y, rd, transform=ax.get_yaxis_transform(), ha="right", va="center",
            color=STYLE[rd][0], fontweight="bold")
    y -= 1
    for key, lab, filled in present:
        r = lr[(rd, key)]
        dot(ax, float(r["lr"]), y, float(r["lo"]), float(r["hi"]), rd, filled=filled)
        ticks.append(y); labels.append(lab)
        ax.text(1.03, y, f"{r['k_change']}/{r['n_change']}\\ \\ {r['k_quiet']}/{r['n_quiet']}",
                transform=ax.get_yaxis_transform(), ha="left", va="center", color="#333333")
        y -= 1
    y -= 0.25
ax.text(1.03, 0.6, "change\\ \\ quiet", transform=ax.get_yaxis_transform(), ha="left", va="center", color="#333333")
ax.set_xscale("log")
ax.axvline(1, **ZERO)
ax.set_yticks(ticks, labels)
ax.tick_params(axis="y", length=0, pad=3)
ax.set_ylim(y + 0.6, 1.0)
ax.set_xlim(4e-3, 40)
ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(r"Likelihood ratio (log scale)")
fig.subplots_adjust(left=0.30, right=0.66, top=1 - 0.015 * 214 / 188, bottom=0.145 * 214 / 188)
fig.savefig(OUT / "fig_lr.pdf")
plt.close(fig)

# ---- Figure: the threshold rule after a missing reading (Proposition 2) ---------------------------
# Each response's expected loss pi*A + (1-pi)*B from the calibration estimates (threshold_losses.csv);
# the lower envelope is the rule; the marker is the reader's posterior at the test share.
tl = rows("threshold_losses.csv") if (DATA / "threshold_losses.csv").exists() else []
if tl:
    RESP = [("keep", "keep", (0, ())), ("hold_standing", "hold, standing plan", (0, (5, 2))),
            ("hold_nothing", "hold, nothing released", (0, (1, 1.5))), ("hedge", "hedge", (0, (3, 1, 1, 1))),
            ("confirm", "confirm", (0, (6, 1.5, 1, 1.5, 1, 1.5))), ("recheck", "recheck", (0, (2, 2)))]
    NAME = dict((k, n) for k, n, _ in RESP)
    import numpy as np
    xs = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 150 * BP), sharey=True)
    for ax, rd in zip(axes, READERS):
        lines = {r["response"]: (float(r["A"]), float(r["B"])) for r in tl if r["reader"] == rd}
        pi = float(next(r["pi_test"] for r in tl if r["reader"] == rd))
        choice = next(r["choice"] for r in tl if r["reader"] == rd)
        for key, lab, ls in RESP:
            if key in lines:
                a, b = lines[key]
                ax.plot(xs, xs * a + (1 - xs) * b, color="#8c8c8c", lw=0.9, ls=ls, zorder=1)
        env = np.min([xs * a + (1 - xs) * b for a, b in lines.values()], axis=0)
        ax.plot(xs, env, color=STYLE[rd][0], lw=2.4, zorder=2, solid_capstyle="round")
        a, b = lines[choice]
        c, m = STYLE[rd]
        ax.axvline(pi, color=c, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ax.plot([pi], [pi * a + (1 - pi) * b], marker=m, ms=5, color=c, mec="black", mew=0.6, zorder=3)
        ax.set_title(f"{rd}\n{NAME[choice]} at $\\pi={pi:.2f}$", loc="left", pad=3, color=c, linespacing=1.1)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.2)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel(r"Posterior $\pi$ after $\bot$")
    axes[0].set_ylabel("Expected loss")
    handles = [Line2D([], [], color="#8c8c8c", lw=0.9, ls=ls, label=lab) for _, lab, ls in RESP]
    handles.append(Line2D([], [], color="#333333", lw=2.0, label="rule (lower envelope)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.53, -0.01),
               handlelength=2.6, columnspacing=1.0, handletextpad=0.4)
    fig.subplots_adjust(left=0.075, right=0.99, top=1 - 0.14 * 166 / 150, bottom=0.38 * 166 / 150, wspace=0.10)
    fig.savefig(OUT / "fig_threshold.pdf")
    plt.close(fig)
    print("wrote fig_threshold.pdf")


# ---- Figure: every several-epoch setting, rule minus keep (x) against rule minus always-hold (y) ---
gd = rows("grid_differences.csv") if (DATA / "grid_differences.csv").exists() else []
if gd:
    fig, axes = plt.subplots(2, 2, figsize=(COL, 212 * BP), sharex=True, sharey=True)
    for ax, rd in zip(axes.flat, READERS):
        c, m = STYLE[rd]
        xs_ = [float(r["minus_keep"]) for r in gd if r["reader"] == rd]
        ys_ = [float(r["minus_hold"]) for r in gd if r["reader"] == rd]
        ax.axvline(0, **ZERO); ax.axhline(0, **ZERO)
        ax.scatter(xs_, ys_, s=9, marker=m, facecolor=c, edgecolor="none", alpha=0.45, zorder=3)
        ax.set_title(rd, loc="left", pad=2, color=c)
        ax.set_xlim(-0.55, 0.05); ax.set_ylim(-0.08, 0.05)
        ax.set_xticks([-0.4, -0.2, 0], ["$-0.4$", "$-0.2$", "0"])
        ax.set_yticks([-0.05, 0, 0.05], ["$-0.05$", "0", "0.05"])
    for ax in axes[1]:
        ax.set_xlabel("Rule minus keep")
    fig.supylabel("Rule minus always-hold", x=0.01, fontsize=9)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.93, bottom=0.15, wspace=0.12, hspace=0.32)
    fig.savefig(OUT / "fig_grid.pdf")
    plt.close(fig)
    print("wrote fig_grid.pdf")

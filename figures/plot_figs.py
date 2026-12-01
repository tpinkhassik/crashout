"""Redraw the three scaling-report figures in the paper's house style.

    /data/oasys/jacobli/pearwork/envs/libero/bin/python figures/plot_figs.py

Numbers are the ones Antigravity's generate_plots.py / metrics_summary.json used.
Figures are 10.5 in wide so text stays ~6 pt when scaled to a 5.5 in text width.
"""

import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
for f in os.listdir(os.path.join(HERE, "fonts")):
    font_manager.fontManager.addfont(os.path.join(HERE, "fonts", f))

INK, GRID, MUTE, MIT_RED, BAND = "#111111", "#E6E6E6", "#666666", "#A31F34", "#FDF3D6"
# (line / edge colour, pastel fill)
BLUE, GREEN, ORANGE = ("#5B84B8", "#BCD0E8"), ("#5B8F3A", "#CBE0BD"), ("#E08A3C", "#F3CFAE")
GOLD, RED, GREY = ("#C9A227", "#FBE29A"), ("#D9362B", "#F2B8B5"), ("#8A8A8A", "#E6E6E6")
METHOD = {"ce": BLUE, "dpace": ORANGE, "kl": GOLD, "eal": GREEN}
FIGSIZE = (10.5, 3.5)

plt.rcParams.update({
    "font.family": "Open Sans", "font.size": 10.5, "pdf.fonttype": 42,
    "axes.edgecolor": INK, "axes.linewidth": 1.2, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "xtick.color": INK, "ytick.color": INK,
    "legend.fontsize": 9.5, "legend.frameon": False, "hatch.linewidth": 0.8,
})


def style(ax, title):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_position(("outward", 4))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=4, width=1.2)
    ax.text(0.5, 1.05, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=13.5, fontweight="bold")


def bars(ax, x, vals, w, col, label=None):
    return ax.bar(x, vals, width=w, color=col[1], edgecolor=INK, linewidth=1.1, label=label)


def inside(ax, rects, texts):
    """Value labels written vertically inside the top of each bar, so they can never spill onto a neighbour."""
    lo, hi = ax.get_ylim()
    for r, t in zip(rects, texts):
        if t:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() - 0.02 * (hi - lo), t, rotation=90,
                    ha="center", va="top", fontsize=8.5,
                    bbox=dict(facecolor=r.get_facecolor(), edgecolor="none", pad=0.8))  # keeps text legible over hatching


def broken_axis(ax, lo, hi, ticks):
    """Y-axis that skips from 0 to the data range: the bottom tick reads 0 and a double slash marks the gap."""
    ax.set_ylim(lo, hi)
    ax.set_yticks([lo] + list(ticks), ["0"] + [f"{t:g}" for t in ticks])
    mid, gap = (lo + ticks[0]) / 2, (hi - lo) * 0.014
    on_spine = ax.get_yaxis_transform() + matplotlib.transforms.ScaledTranslation(-4 / 72, 0, ax.figure.dpi_scale_trans)
    ax.plot([0, 0], [mid - gap, mid + gap], color="white", linewidth=3, transform=on_spine, clip_on=False, zorder=5, solid_capstyle="butt")
    ax.plot([0, 0], [mid - gap, mid + gap], linestyle="none", marker=[(-1, -0.55), (1, 0.55)], markersize=9,
            markeredgewidth=1.2, color=INK, transform=on_spine, clip_on=False, zorder=6)


def line(ax, x, y, col, label, ls="-", lw=2.2, ms=6.5, z=3):
    ax.plot(x, y, ls, color=col[0], linewidth=lw, marker="o", markersize=ms, markerfacecolor=col[1],
            markeredgecolor=INK, markeredgewidth=1.2, label=label, zorder=z)


def check_text_overlap(fig, stem):
    """Self-check: fail loudly if any two visible text labels overlap (in-bar value labels excluded)."""
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_rotation() != 90]
    boxes = [(t, t.get_window_extent(r).shrunk(0.98, 0.9)) for t in texts]
    clashes = [(a.get_text(), b.get_text()) for (a, ba), (b, bb) in itertools.combinations(boxes, 2) if ba.overlaps(bb)]
    assert not clashes, f"{stem}: overlapping text {clashes}"


def save(fig, stem):
    fig.canvas.draw()
    check_text_overlap(fig, stem)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(os.path.join(HERE, f"{stem}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)


def fig1():
    fig, (a, b) = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.2})
    names = ["Base\n(0-shot)", "Text-only\n(no vision)", "D-PACE\n(10 ep)", "Soft KL\n(10 ep)", "Hard CE\n(10 ep)", "EAL\n(10 ep)"]
    offline = [3.894, 4.225, 4.518, 4.548, 4.499, 4.529]
    gso = [3.255, 3.026, 3.585, 3.613, 3.689, 3.676]
    x, w = np.arange(6), 0.38
    style(a, "(a) Offline Proxy vs. Live Serving (GSO Val)")
    go, gl = bars(a, x - w / 2, offline, w, BLUE, "Offline GSO val"), bars(a, x + w / 2, gso, w, GREEN, "Live GSO val")
    a.set_xticks(x, names)
    broken_axis(a, 2.5, 5.1, [3, 3.5, 4, 4.5, 5])
    inside(a, go, [f"{v:.2f}" for v in offline])
    inside(a, gl, [f"{v:.2f}" + ("*" if i == 3 else "") for i, v in enumerate(gso)])
    a.set_ylabel("Mean acceptance length")
    a.legend(loc="upper left", ncol=3, columnspacing=1.6, handlelength=1.3, bbox_to_anchor=(0, 1.03))

    style(b, "(b) Live GSO Throughput")
    active = [110.51, 119.87, 120.51, 112.97, 134.19]
    e2e = [101.44, 109.77, 112.19, 101.88, 125.17]
    xb, wb = np.arange(5), 0.38
    ga, ge = bars(b, xb - wb / 2, active, wb, BLUE, "Active generation"), bars(b, xb + wb / 2, e2e, wb, GREY, "End-to-end (incl. sim)")
    b.set_xticks(xb, ["Base", "D-PACE", "Soft KL", "Hard CE", "EAL"])
    broken_axis(b, 80, 150, [90, 100, 110, 120, 130, 140, 150])
    inside(b, ga, [f"{v:.1f}" for v in active])
    inside(b, ge, [f"{v:.1f}" for v in e2e])
    b.set_ylabel("Tokens / s (1× H200)")
    b.legend(loc="upper left", bbox_to_anchor=(0, 1.03))
    fig.text(0.125, -0.1, "*Soft KL clean live acceptance: 3.61 (3.32 raw with one target repetition loop).",
             fontsize=8.5, style="italic", color=MUTE)
    save(fig, "fig1_method_comparison")


def fig2():
    fig, (a, b) = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.24})
    style(a, "(a) Survival Along the Draft Block")
    pos = np.arange(7)
    base = [76.55, 54.56, 36.63, 24.19, 15.87, 10.56, 7.15]
    eal = [80.39, 60.92, 44.85, 32.02, 22.64, 15.82, 11.01]
    a.fill_between(pos, base, eal, color=GREEN[1], alpha=0.45, linewidth=0, zorder=1)
    line(a, pos, [74.50, 50.40, 33.00, 20.20, 12.20, 7.50, 4.70], RED, "Text-only", ls=":", lw=1.9, ms=5.5)
    line(a, pos, base, GREY, "Base 0-shot", ls=":", lw=2)
    line(a, pos, [79.38, 59.30, 42.93, 30.22, 21.23, 14.95, 10.44], ORANGE, "D-PACE 10 ep")
    line(a, pos, [80.25, 60.66, 44.48, 32.09, 23.00, 16.55, 11.91], BLUE, "Hard CE 10 ep")
    line(a, pos, eal, GREEN, "EAL 10 ep", z=4)
    a.set_xticks(pos, [f"Pos {i}" for i in pos])
    a.set_ylim(0, 85)
    a.set_ylabel("Cumulative acceptance rate (%)")
    h, l = a.get_legend_handles_labels()
    a.legend(h[::-1], l[::-1], loc="upper right")

    style(b, "(b) Budget Scaling on GSO Validation")
    small = [4.333, 4.364, 4.376, 4.367, 3.376]
    big = [4.499, 4.518, 4.548, 4.529, 3.676]
    x, w = np.arange(5), 0.38
    gs, gb = bars(b, x - w / 2, small, w, GREY, "4 epochs, 512 anchors"), bars(b, x + w / 2, big, w, BLUE, "10 epochs, 1024 anchors")
    for g in (gs, gb):
        g[4].set_hatch("///")  # live serving, not the offline proxy
    b.axvline(3.5, color=MUTE, linestyle="--", linewidth=1)
    b.plot([3.55, 4.5], [3.255, 3.255], color=MUTE, linestyle=":", linewidth=1.3, label="Base, live")
    b.set_xticks(x, ["Hard CE\n(offline)", "D-PACE\n(offline)", "Soft KL\n(offline)", "EAL\n(offline)", "EAL\n(live)"])
    b.set_xlim(-0.55, 4.55)
    broken_axis(b, 3.0, 5.6, [3.5, 4, 4.5, 5])
    inside(b, gs, [f"{v:.2f}" for v in small])
    inside(b, gb, [f"{v:.2f}" for v in big])
    for i, (r, v, sm) in enumerate(zip(gb, big, small)):
        b.text(r.get_x() + r.get_width() / 2, v + 0.025, f"{v - sm:+.2f}", ha="center", va="bottom", fontsize=9.5,
               fontweight="semibold", color=MIT_RED if i == 4 else INK)  # the live gain is the headline number
    b.set_ylabel("GSO validation acceptance length")
    b.legend(loc="upper left", bbox_to_anchor=(0, 1.03))
    save(fig, "fig2_position_and_ood")


def fig3():
    fig, (a, b) = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.24})
    style(a, "(a) Epoch Saturation on Pilot Data")
    base = 3.8937
    curves = {  # val_accept_len per epoch, 1024 anchors
        "kl": ("Soft KL", [4.1816, 4.2792, 4.3776, 4.4668, 4.4713, 4.4912, 4.5405, 4.5372, 4.5508, 4.5482]),
        "eal": ("EAL", [4.2061, 4.2758, 4.3627, 4.4245, 4.4702, 4.4914, 4.5196, 4.5202, 4.5237, 4.5293]),
        "dpace": ("D-PACE", [4.1863, 4.2625, 4.3253, 4.4059, 4.4455, 4.4854, 4.5222, 4.5062, 4.5188, 4.5183]),
        "ce": ("Hard CE", [4.1976, 4.251, 4.3419, 4.3984, 4.4362, 4.464, 4.4921, 4.4753, 4.5044, 4.4988]),
    }
    a.axvspan(7, 10.25, color=BAND, linewidth=0, zorder=0)  # plateau: <0.01 gain past epoch 7
    a.axhline(base, color=MUTE, linestyle=":", linewidth=1.3, zorder=1)
    for k, (name, vals) in curves.items():
        line(a, range(11), [base] + vals, METHOD[k], f"{name} (1024)", lw=2, ms=6)
    line(a, range(5), [base, 4.2298, 4.3235, 4.3504, 4.3665], (GREEN[0], "#EBF3E5"), "EAL (512)", ls="--", lw=1.7, ms=5.5)
    a.set_xticks(range(11))
    a.set_xlim(-0.2, 10.25)
    broken_axis(a, 3.8, 4.62, [3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6])
    a.set_xlabel("Training epoch")
    a.set_ylabel("Validation acceptance length")
    h, l = a.get_legend_handles_labels()
    h += [plt.Line2D([], [], color=MUTE, linestyle=":", linewidth=1.3)]
    l += ["Base drafter"]
    a.legend(h, l, loc="lower right", bbox_to_anchor=(1.0, 0.13))

    style(b, "(b) Tokens Lost Past the 64k Cap")
    kept, cut = np.array([3.66, 1.09, 1.41, 1.92]), np.array([0.00, 0.00, 0.78, 3.32])
    x, w = np.arange(4), 0.55
    bars(b, x, kept, w, BLUE, "Within first 64k slice (8.08M, 66.3%)")
    b.bar(x, cut, bottom=kept, width=w, color=RED[1], edgecolor=INK, linewidth=1.1, hatch="///", label="Past 64k slice cap (4.10M, 33.7%)")
    for i, (k, c) in enumerate(zip(kept, cut)):
        b.text(i, k + c + 0.08, f"{k + c:.2f}M", ha="center", va="bottom", fontsize=9.5, fontweight="semibold")
        if c > 0.5:
            b.text(i, k + c / 2, f"{c:.2f}M\nmissed", ha="center", va="center", fontsize=8.5, linespacing=1.1,
                   bbox=dict(facecolor=RED[1], edgecolor="none", pad=1))
    b.set_xticks(x, ["<32k\n(332 eps)", "32k–64k\n(31 eps)", "64k–128k\n(25 eps)", "128k–257k\n(32 eps)"])
    b.set_ylim(0, 7)
    b.set_ylabel("PEAR-generated training tokens (M)")
    b.legend(loc="upper left", bbox_to_anchor=(0, 1.03))
    save(fig, "fig3_scaling_roadmap")


if __name__ == "__main__":
    fig1(), fig2(), fig3()

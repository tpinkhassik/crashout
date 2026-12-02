"""Generate Fig 5: Live vLLM Serving Acceptance Length on Unseen LIBERO-10.

    /data/oasys/jacobli/pearwork/envs/libero/bin/python figures/plot_live_final.py
"""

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

INK, GRID, MIT_RED = "#111111", "#E6E6E6", "#A31F34"
GREY = ("#8A8A8A", "#E6E6E6")
GREEN = ("#5B8F3A", "#CBE0BD")
BLUE = ("#5B84B8", "#BCD0E8")

plt.rcParams.update({
    "font.family": "Open Sans", "font.size": 10.5, "pdf.fonttype": 42,
    "axes.edgecolor": INK, "axes.linewidth": 1.2, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "xtick.color": INK, "ytick.color": INK,
})


def style(ax, title):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_position(("outward", 4))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=4, width=1.2)
    ax.text(0.5, 1.05, title, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=13.0, fontweight="bold")


def broken_axis(ax, lo, hi, ticks):
    ax.set_ylim(lo, hi)
    ax.set_yticks([lo] + list(ticks), ["0"] + [f"{t:g}" for t in ticks])
    mid, gap = (lo + ticks[0]) / 2, (hi - lo) * 0.014
    on_spine = ax.get_yaxis_transform() + matplotlib.transforms.ScaledTranslation(-4 / 72, 0, ax.figure.dpi_scale_trans)
    ax.plot([0, 0], [mid - gap, mid + gap], color="white", linewidth=3, transform=on_spine,
            clip_on=False, zorder=5, solid_capstyle="butt")
    ax.plot([0, 0], [mid - gap, mid + gap], linestyle="none", marker=[(-1, -0.55), (1, 0.55)],
            markersize=9, markeredgewidth=1.2, color=INK, transform=on_spine, clip_on=False, zorder=6)


# Consistent token-weighted live acceptance length: 1 + 7 * sum(accepted) / sum(drafted)
L10_VALS = [3.245, 3.733, 3.788]
LABELS = ["Base", "PEARFlash", "PEAR-DFlash2"]
COLORS = [GREY[1], GREEN[1], BLUE[1]]

fig, ax = plt.subplots(figsize=(5.4, 3.8))
fig.subplots_adjust(top=0.84, bottom=0.14, left=0.15, right=0.96)

x = np.arange(3)
w = 0.52

style(ax, "Out-of-Distribution Held-Out (Live LIBERO-10)")
rects = ax.bar(x, L10_VALS, width=w, color=COLORS, edgecolor=INK, linewidth=1.2)
broken_axis(ax, 2.75, 4.12, [3.0, 3.25, 3.5, 3.75, 4.0])
ax.set_xticks(x, LABELS)
ax.set_ylabel("Live mean acceptance length")

for i, (r, v) in enumerate(zip(rects, L10_VALS)):
    if i == 0:
        tag, col = f"{v:.2f}", INK
    elif i == 1:
        tag, col = f"{v:.2f}\n(+{(v / L10_VALS[0] - 1) * 100:.1f}%)", MIT_RED
    else:
        tag, col = f"{v:.2f}\n(+{(v / L10_VALS[0] - 1) * 100:.1f}%)", INK
    ax.text(r.get_x() + r.get_width() / 2, v + 0.035, tag, ha="center", va="bottom",
            fontsize=10.0, fontweight="bold", color=col)

for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
    out = os.path.join(HERE, f"fig5_live_results.{ext}")
    fig.savefig(out, **kw)
    print(f"Saved {out}")

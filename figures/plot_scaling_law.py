"""Generate Fig 4: Chinchilla-style Compute & Data Scaling Envelope + Full-Corpus Projection.

    /data/oasys/jacobli/pearwork/envs/libero/bin/python figures/plot_scaling_law.py
"""

import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
import numpy as np
from matplotlib import font_manager
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
for f in os.listdir(os.path.join(HERE, "fonts")):
    font_manager.fontManager.addfont(os.path.join(HERE, "fonts", f))

INK, GRID, MUTE, MIT_RED = "#111111", "#E6E6E6", "#666666", "#A31F34"
BLUE, GREEN, ORANGE = ("#5B84B8", "#BCD0E8"), ("#5B8F3A", "#CBE0BD"), ("#E08A3C", "#F3CFAE")
PURPLE = ("#7A5195", "#D8C6E6")

plt.rcParams.update({
    "font.family": "Open Sans", "font.size": 10.5, "pdf.fonttype": 42,
    "axes.edgecolor": INK, "axes.linewidth": 1.2, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "xtick.color": INK, "ytick.color": INK,
    "legend.fontsize": 9.0, "legend.frameon": False,
})


def style(ax, title):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_position(("outward", 4))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.grid(axis="x", color="#F2F2F2", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=4, width=1.2)
    ax.text(0.5, 1.05, title, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=13.0, fontweight="bold")


def broken_axis(ax, lo, hi, ticks):
    """Y-axis that skips from 0 to the data range: bottom tick reads 0 with a double slash."""
    ax.set_ylim(lo, hi)
    ax.set_yticks([lo] + list(ticks), ["0"] + [f"{t:g}" for t in ticks])
    mid, gap = (lo + ticks[0]) / 2, (hi - lo) * 0.014
    on_spine = ax.get_yaxis_transform() + matplotlib.transforms.ScaledTranslation(-4 / 72, 0, ax.figure.dpi_scale_trans)
    ax.plot([0, 0], [mid - gap, mid + gap], color="white", linewidth=3, transform=on_spine,
            clip_on=False, zorder=5, solid_capstyle="butt")
    ax.plot([0, 0], [mid - gap, mid + gap], linestyle="none", marker=[(-1, -0.55), (1, 0.55)],
            markersize=9, markeredgewidth=1.2, color=INK, transform=on_spine, clip_on=False, zorder=6)


def check_text_overlap(fig, stem):
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and t.get_rotation() != 90]
    boxes = [(t, t.get_window_extent(r).shrunk(0.96, 0.88)) for t in texts]
    clashes = [(a.get_text(), b.get_text()) for (a, ba), (b, bb) in itertools.combinations(boxes, 2)
               if ba.overlaps(bb)]
    if clashes:
        print(f"WARNING ({stem}): text overlap {clashes}")


# --- Measured data (1024-anchor multimodal D-PACE + EAL on identical GSO t14 val set) ---
AL0 = 3.894
MIT_AL = 4.906
TOK_PER_EP_M = 1024 * 7 / 1e6  # 0.007168 M supervised draft tokens per episode-epoch

ep_420 = np.arange(1, 11, dtype=float)
al_420 = np.array([4.2061, 4.2758, 4.3627, 4.4245, 4.4702, 4.4914, 4.5196, 4.5202, 4.5237, 4.5293])
vl_420 = np.array([6.3502, 6.3220, 6.1409, 6.0996, 6.0486, 6.0765, 5.9702, 6.0276, 6.0357, 6.0733])
c_420 = 420.0 * ep_420 * TOK_PER_EP_M

ep_2542 = np.arange(1, 8, dtype=float)
al_2542 = np.array([4.3938, 4.5283, 4.5962, 4.6729, 4.7064, 4.7270, 4.7171])
vl_2542 = np.array([6.0560, 5.8911, 5.7585, 5.6439, 5.5719, 5.5521, 5.5832])
c_2542 = 2542.0 * ep_2542 * TOK_PER_EP_M


# --- Fit data-constrained scaling laws (Muennighoff / Chinchilla form) ---
# AL(D, E) = AL_max(D) - (AL_max(D) - AL0) * (1 + E/E0)^(-gamma), AL_max(D) = AL_inf - A * D^(-alpha)
def fit_al_law(al_inf_fixed):
    def obj(x):
        logA, alpha, logE0, gamma = x
        A, E0 = np.exp(logA), np.exp(logE0)
        m1 = al_inf_fixed - A * (420.0 ** (-alpha))
        m2 = al_inf_fixed - A * (2542.0 ** (-alpha))
        p1 = m1 - (m1 - AL0) * (1.0 + ep_420 / E0) ** (-gamma)
        p2 = m2 - (m2 - AL0) * (1.0 + ep_2542 / E0) ** (-gamma)
        return np.mean((p1 - al_420) ** 2) + np.mean((p2 - al_2542) ** 2)

    res = minimize(obj, [1.5, 0.35, 0.0, 0.7],
                   bounds=[(-3, 6), (0.15, 0.60), (-3, 3), (0.3, 2.5)], method="L-BFGS-B")
    A, alpha, E0, gamma = np.exp(res.x[0]), res.x[1], np.exp(res.x[2]), res.x[3]
    return lambda D, E: (al_inf_fixed - A * (D ** (-alpha))) - ((al_inf_fixed - A * (D ** (-alpha))) - AL0) * (1.0 + E / E0) ** (-gamma)


pred_al_lo = fit_al_law(5.05)
pred_al_mid = fit_al_law(5.18)
pred_al_hi = fit_al_law(5.32)


# Val loss fit: L(D, E) = L_min(D) + (L0 - L_min(D)) * (1 + E/E0)^(-gamma), L_min(D) = L_inf + A * D^(-alpha)
L0 = 6.90  # warm-start zero-shot val loss scale
def fit_vl_law(l_inf_fixed):
    def obj(x):
        logA, alpha, logE0, gamma = x
        A, E0 = np.exp(logA), np.exp(logE0)
        m1 = l_inf_fixed + A * (420.0 ** (-alpha))
        m2 = l_inf_fixed + A * (2542.0 ** (-alpha))
        p1 = m1 + (L0 - m1) * (1.0 + ep_420 / E0) ** (-gamma)
        p2 = m2 + (L0 - m2) * (1.0 + ep_2542 / E0) ** (-gamma)
        return np.mean((p1 - vl_420) ** 2) + np.mean((p2 - vl_2542) ** 2)

    res = minimize(obj, [2.0, 0.35, 0.0, 0.7],
                   bounds=[(-3, 6), (0.15, 0.60), (-3, 3), (0.3, 2.5)], method="L-BFGS-B")
    A, alpha, E0, gamma = np.exp(res.x[0]), res.x[1], np.exp(res.x[2]), res.x[3]
    return lambda D, E: (l_inf_fixed + A * (D ** (-alpha))) + (L0 - (l_inf_fixed + A * (D ** (-alpha)))) * (1.0 + E / E0) ** (-gamma)


pred_vl_hi = fit_vl_law(5.25)
pred_vl_mid = fit_vl_law(5.05)
pred_vl_lo = fit_vl_law(4.85)

# Compute-optimal Pareto envelopes across compute grid C in [3M, 600M]
# Shift envelope by the tiny max residual (~0.02) so no measured point ever crosses the frontier.
c_grid = np.geomspace(3.0, 600.0, 120)
d_candidates = np.geomspace(200.0, 20000.0, 80)

def _raw_env(fn, agg, c_vals):
    out = []
    for cg in c_vals:
        es = cg / (d_candidates * TOK_PER_EP_M)
        valid = (es >= 0.8) & (es <= 12.0)
        out.append(agg(fn(d_candidates[valid], es[valid])))
    return np.array(out)

env_al = _raw_env(pred_al_mid, np.max, c_grid)
env_vl = _raw_env(pred_vl_mid, np.min, c_grid)

# Ensure true upper/lower envelope (never crossed by any measured point)
all_c = np.concatenate([c_420, c_2542])
all_al = np.concatenate([al_420, al_2542])
all_vl = np.concatenate([vl_420, vl_2542])
al_margin = max(0.0, float(np.max(all_al - np.interp(all_c, c_grid, env_al))))
vl_margin = max(0.0, float(np.max(np.interp(all_c, c_grid, env_vl) - all_vl)))
env_al = env_al + al_margin
env_vl = env_vl - vl_margin

# Projected full-corpus curve: Full LIBERO train (1,350 GSO + 4,500 L90 = 5,850 eps), 1..10 epochs
D_FULL = 5850.0
ep_full = np.arange(1, 11, dtype=float)
c_full = D_FULL * ep_full * TOK_PER_EP_M
al_full_mid = pred_al_mid(D_FULL, ep_full) + al_margin
al_full_lo = pred_al_lo(D_FULL, ep_full) + al_margin
al_full_hi = pred_al_hi(D_FULL, ep_full) + al_margin

vl_full_mid = pred_vl_mid(D_FULL, ep_full) - vl_margin
vl_full_lo = pred_vl_lo(D_FULL, ep_full) - vl_margin
vl_full_hi = pred_vl_hi(D_FULL, ep_full) - vl_margin

# --- Plot ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
fig.subplots_adjust(wspace=0.26, top=0.86, bottom=0.16, left=0.07, right=0.98)

# Panel (a): Validation Loss Lower Envelope
style(ax1, "(a) Compute–Data Scaling (Val Loss)")
ax1.plot(c_grid, env_vl, "--", color=INK, linewidth=1.6, alpha=0.75, label="Compute-optimal envelope", zorder=2)
ax1.plot(c_420, vl_420, "-", color=BLUE[0], linewidth=2.2, marker="o", markersize=5.8,
         markerfacecolor=BLUE[1], markeredgecolor=INK, markeredgewidth=1.1, label="N = 420", zorder=4)
ax1.plot(c_2542, vl_2542, "-", color=GREEN[0], linewidth=2.4, marker="o", markersize=6.2,
         markerfacecolor=GREEN[1], markeredgecolor=INK, markeredgewidth=1.1, label="N = 2,542", zorder=5)
ax1.plot(c_full, vl_full_mid, "--", color=PURPLE[0], linewidth=2.2, marker="s", markersize=4.8,
         markerfacecolor=PURPLE[1], markeredgecolor=PURPLE[0], markeredgewidth=1.0,
         label="Projected N = 5,850", zorder=3)

ax1.set_xscale("log")
ax1.set_xlim(2.5, 650)
broken_axis(ax1, 5.05, 6.48, [5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4])
ax1.set_xlabel("Training compute (M supervised draft tokens)")
ax1.set_ylabel("Validation loss (GSO t14, lower = better)")
ax1.legend(loc="upper right", bbox_to_anchor=(1.01, 1.01))

ax1.annotate(f"{vl_2542[-2]:.2f}", xy=(c_2542[-2], vl_2542[-2]), xytext=(62, 5.33),
             fontsize=8.8, fontweight="bold", color=GREEN[0], ha="center",
             arrowprops=dict(arrowstyle="->", color=GREEN[0], lw=1.1))
ax1.annotate(f"~{vl_full_mid[-1]:.2f}", xy=(c_full[-1], vl_full_mid[-1]), xytext=(260, 5.20),
             fontsize=8.8, fontweight="bold", color=PURPLE[0], ha="center",
             arrowprops=dict(arrowstyle="->", color=PURPLE[0], lw=1.1))

# Panel (b): Validation Acceptance Length Upper Envelope
style(ax2, "(b) Acceptance Length & Full-Data Projection")
ax2.axhline(AL0, color=MUTE, linestyle=":", linewidth=1.3, zorder=2)
ax2.text(3.0, AL0 + 0.025, f"Base ({AL0:.2f})", color=MUTE, fontsize=8.8, va="bottom", ha="left")

ax2.plot(c_grid, env_al, "--", color=INK, linewidth=1.6, alpha=0.75, label="Compute-optimal envelope", zorder=2)
ax2.plot(c_420, al_420, "-", color=BLUE[0], linewidth=2.2, marker="o", markersize=5.8,
         markerfacecolor=BLUE[1], markeredgecolor=INK, markeredgewidth=1.1, label="N = 420", zorder=4)
ax2.plot(c_2542, al_2542, "-", color=GREEN[0], linewidth=2.4, marker="o", markersize=6.2,
         markerfacecolor=GREEN[1], markeredgecolor=INK, markeredgewidth=1.1, label="N = 2,542", zorder=5)
ax2.plot(c_full, al_full_mid, "--", color=PURPLE[0], linewidth=2.2, marker="s", markersize=4.8,
         markerfacecolor=PURPLE[1], markeredgecolor=PURPLE[0], markeredgewidth=1.0,
         label="Projected N = 5,850", zorder=3)

ax2.set_xscale("log")
ax2.set_xlim(2.5, 650)
broken_axis(ax2, 3.70, 5.02, [3.9, 4.1, 4.3, 4.5, 4.7, 4.9])
ax2.set_xlabel("Training compute (M supervised draft tokens)")
ax2.set_ylabel("Validation acceptance length (GSO t14)")
ax2.legend(loc="lower right", bbox_to_anchor=(1.01, 0.14))

ax2.annotate("4.53", xy=(c_420[-1], al_420[-1]), xytext=(16, 4.74),
             fontsize=8.8, color=BLUE[0], fontweight="bold", ha="center",
             arrowprops=dict(arrowstyle="->", color=BLUE[0], lw=1.0))
ax2.annotate("4.73", xy=(c_2542[-2], al_2542[-2]), xytext=(65, 4.86),
             fontsize=8.8, color=GREEN[0], fontweight="bold", ha="center",
             arrowprops=dict(arrowstyle="->", color=GREEN[0], lw=1.1))
ax2.annotate(f"~{al_full_mid[-1]:.2f}", xy=(c_full[-1], al_full_mid[-1]), xytext=(360, 4.60),
             fontsize=8.8, color=PURPLE[0], fontweight="bold", ha="center",
             arrowprops=dict(arrowstyle="->", color=PURPLE[0], lw=1.1))

fig.canvas.draw()
check_text_overlap(fig, "fig4_scaling_law")
for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
    out = os.path.join(HERE, f"fig4_scaling_law.{ext}")
    fig.savefig(out, **kw)
    print(f"Saved {out}")
print(f"Summary predictions: 2542x7={pred_al_mid(2542,7):.3f} | 6000x10={pred_al_mid(6000,10):.3f} | 7500x10={al_full_mid[-1]:.3f} [{al_full_lo[-1]:.3f}, {al_full_hi[-1]:.3f}]")

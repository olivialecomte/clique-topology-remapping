"""Slide 10 (H1): Betti curves of the three conditions against geometric and shuffled controls.

Bands = middle 95 % of the control curves (geometric: 100 matrices, shuffled: 1000), line = control median.
Coloured lines = wake / REM-same / REM-remapped (seed 0). No titles or legends.

Outputs (figures/slides/):
  s10_betti_curves.png        β₁, β₂, β₃ side by side
  s10_betti_b1/b2/b3.png      one panel each

Run:  uv run python src/slide_betti.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from betti import RHO, betti_curves
from controls import load_controls
from correlations import correlation_matrix
from simulate import load_simulation

OUT = Path("figures/slides")
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
COL = {"wake": "#2a78d6", "rem_same": "#eb6834", "rem_remapped": "#1baf7a"}
GEO, SHUF = "#b9b7ae", "#e7e6e1"           # geometric band darker, shuffled band lighter
plt.rcParams.update({"font.size": 18, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.linewidth": 1.2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})

sim = load_simulation("data/simulation_seed0.npz")
data = {k: betti_curves(correlation_matrix(sim[k])) for k in COL}
geo, shuf = load_controls("data/controls_N60.npz")


def panel(ax, m):
    for ctrl, col, edge in [(shuf, SHUF, "#c9c7bf"), (geo, GEO, MUTED)]:
        lo, med, hi = np.percentile(ctrl[:, m], [2.5, 50, 97.5], axis=0)
        ax.fill_between(RHO, lo, hi, color=col, lw=0, zorder=0)
        ax.plot(RHO, med, color=edge, lw=1.5, ls="--", zorder=1)
    for k in COL:
        ax.plot(RHO, data[k][m], color=COL[k], lw=2.2, zorder=3)
    ax.set(xlim=(0, 0.6), ylim=(0, None), xticks=[0, 0.2, 0.4, 0.6], xlabel="ρ")
    ax.set_ylabel(f"β{'₁₂₃'[m]}")


fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
for m, ax in enumerate(axes):
    panel(ax, m)
fig.savefig(OUT / "s10_betti_curves.png", dpi=200, facecolor="white")
plt.close(fig)

for m in range(3):
    fig, ax = plt.subplots(figsize=(6, 4.8), constrained_layout=True)
    panel(ax, m)
    fig.savefig(OUT / f"s10_betti_b{m + 1}.png", dpi=200, facecolor="white")
    plt.close(fig)

# zoomed version (second click): same panels, y-axis cut to the data so the three conditions can be compared
#   (controls left out: at this scale they are off the chart and only add clutter)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
for m, ax in enumerate(axes):
    for k in COL:
        ax.plot(RHO, data[k][m], color=COL[k], lw=2.5)
    top = max(data[k][m].max() for k in COL)
    ax.set(xlim=(0, 0.6), ylim=(0, np.ceil(1.3 * top)), xticks=[0, 0.2, 0.4, 0.6], xlabel="ρ")
    ax.set_ylabel(f"β{'₁₂₃'[m]}")
fig.savefig(OUT / "s10_betti_curves_zoom.png", dpi=200, facecolor="white")
plt.close(fig)

print(sorted(p.name for p in OUT.glob("s10_betti*.png")))

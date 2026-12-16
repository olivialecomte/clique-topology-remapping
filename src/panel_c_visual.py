"""Visual explanation of panels (b) and (c) of figures/checkins/02_correlations_check.png.

Same REM-remapped C values plotted three ways, with one pair (cells 5 and 38) highlighted:
  (a) against the distance between the cells' WAKING fields      -> scattered
  (b) against the distance between the fields they have IN REM-remapped -> clean curve
  (c) a SHUFFLED copy of the same C values, against the remapped distance -> scattered against every distance

Run:  uv run python src/panel_c_visual.py   -> figures/checkins/07_panel_c_explained.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from correlations import correlation_matrix, field_distances
from simulate import load_simulation

INK, MUTED, GREEN, GREY, HIGHLIGHT = "#1a1a19", "#6b6a63", "#1baf7a", "#9a998f", "#d03b3b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})

sim = load_simulation("data/simulation_seed0.npz")
iu = np.triu_indices(60, 1)
C = correlation_matrix(sim["rem_remapped"])[iu]
D_wake = field_distances(sim["fields"].centres)[iu]
D_remap = field_distances(sim["fields_remapped"].centres)[iu]
C_shuf = np.random.default_rng(0).permutation(C)          # same values, random order over pairs
k = np.flatnonzero((iu[0] == 5) & (iu[1] == 38))[0]       # the highlighted pair

panels = [
    (D_wake, C, GREEN, "(a) REM-remapped C\n    vs. distance between WAKING fields",
     "= panel (b) of figure 02.\nJudged by the waking map, the pairs make no sense:\n"
     "far-apart cells can be strongly correlated."),
    (D_remap, C, GREEN, "(b) the SAME C values\n    vs. distance between REMAPPED fields",
     "= panel (c) of figure 02.\nJudged by the map REM-remapped actually uses,\n"
     "C falls cleanly with distance: it IS geometric."),
    (D_remap, C_shuf, GREY, "(c) for contrast: C values SHUFFLED\n    vs. distance between remapped fields",
     "This is what 'shuffled rankings' means\n(Giusti's shuffled control). No map explains it.\n"
     "We never did this to REM-remapped."),
]
fig, ax = plt.subplots(1, 3, figsize=(15, 6.2), constrained_layout=True)
for a, (x, y, col, title, note) in zip(ax, panels):
    a.scatter(x, y, s=5, color=col, alpha=0.5, lw=0)
    a.scatter(x[k], y[k], s=90, facecolor="none", edgecolor=HIGHLIGHT, lw=2, zorder=3)
    a.annotate(f"cells 5 & 38\n{x[k]:.2f} m apart", (x[k], y[k]), xytext=(x[k] + 0.2, y[k] - 3.5) if y[k] > 5 else (x[k] + 0.2, y[k] + 3),
               fontsize=8, color=HIGHLIGHT, arrowprops=dict(arrowstyle="-", color=HIGHLIGHT, lw=1))
    a.axhline(1, color=MUTED, lw=1, ls="--")
    rho = spearmanr(y, -x)[0]
    a.text(0.0, -0.17, f"{note}\nRank correlation of C with closeness: {rho:.2f}", transform=a.transAxes,
           ha="left", va="top", fontsize=8.5, color=INK)
    a.set(xlim=(0, 2), ylim=(-0.5, 19.5), xlabel="distance between field centres [m]", ylabel="$C_{ij}$")
    a.set_title(title, loc="left", color=INK)
fig.savefig("figures/checkins/07_panel_c_explained.png", dpi=150)

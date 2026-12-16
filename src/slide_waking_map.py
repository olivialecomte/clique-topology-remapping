"""Slide 11 (waking map): simplified versions of figures/checkins/08_waking_map.png -> figures/slides/s11_*.png

Same panels as the original, with axes and colour scales kept (easier to read), but no titles, legends or notes.
  s11_waking_map.png    all three side by side, one shared colour scale (the slide version)
  s11_map_x.png         waking map (Isomap 1 vs 2), coloured by the rat's true x (m)
  s11_map_y.png         same map, coloured by true y (m)
  s11_aligned_path.png  after alignment: true path (blue) vs path read off the map (yellow), first 2 min, metres
  s11_persistence.png   persistence diagram (backup B8): H0 dark, H1 yellow; all H1 near the diagonal

Run:  uv run python src/slide_waking_map.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from simulate import ARENA, load_simulation
from waking_map import BIN_S, align_to_truth, bin_positions, build_map, map_topology, population_vectors

OUT = Path("figures/slides")
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
WAKE, MAP = "#2a78d6", "#eda100"
plt.rcParams.update({"font.size": 18, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.linewidth": 1.2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


sim = load_simulation("data/simulation_seed0.npz")
X = population_vectors(sim["wake"])
P = bin_positions(sim["path_wake"])
_, Y = build_map(X)
Y_m, err = align_to_truth(Y, P)

for name, c, lab in [("s11_map_x.png", P[:, 0], "x (m)"), ("s11_map_y.png", P[:, 1], "y (m)")]:
    fig, ax = plt.subplots(figsize=(6.4, 5))
    sc = ax.scatter(*Y.T, c=c, cmap="viridis", s=5, lw=0, vmin=0, vmax=ARENA)
    cb = fig.colorbar(sc, ax=ax, ticks=[0, 0.5, 1, 1.5], fraction=0.05, pad=0.03)
    cb.set_label(lab)
    cb.outline.set_visible(False)
    ax.set(aspect="equal", xlabel="Isomap 1", ylabel="Isomap 2", xticks=[-3, 0, 3], yticks=[-2, 0, 2])
    save(fig, name)

fig, ax = plt.subplots(figsize=(5.4, 5))
sl = slice(0, int(120 / BIN_S))
ax.add_patch(plt.Rectangle((0, 0), ARENA, ARENA, fill=False, color=MUTED, lw=1.5))
ax.plot(*P[sl].T, color=WAKE, lw=2)
ax.plot(*Y_m[sl].T, color=MAP, lw=1.8)
ax.set(xlim=(-0.08, ARENA + 0.08), ylim=(-0.08, ARENA + 0.08), aspect="equal",
       xticks=[0, 0.5, 1, 1.5], yticks=[0, 0.5, 1, 1.5], xlabel="x (m)", ylabel="y (m)")
save(fig, "s11_aligned_path.png")

# all three side by side, one shared colour scale for the two maps
fig = plt.figure(figsize=(17, 5))
gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.42, 0.85], wspace=0.12)
for k, (c, lab) in enumerate([(P[:, 0], "x"), (P[:, 1], "y")]):
    ax = fig.add_subplot(gs[0, k])
    sc = ax.scatter(*Y.T, c=c, cmap="viridis", s=4, lw=0, vmin=0, vmax=ARENA)
    ax.set(aspect="equal", xlabel="Isomap 1", xticks=[-3, 0, 3], yticks=[-2, 0, 2])
    ax.set_ylabel("Isomap 2" if k == 0 else "")
    if k == 1:
        ax.set_yticklabels([])
    ax.text(0.03, 0.97, f"colour = {lab}", transform=ax.transAxes, va="top", fontsize=16, color=MUTED)
cb = fig.colorbar(sc, cax=fig.add_subplot(gs[0, 2]), ticks=[0, 0.5, 1, 1.5])
cb.set_label("position (m)")
cb.outline.set_visible(False)
ax = fig.add_subplot(gs[0, 4])
ax.add_patch(plt.Rectangle((0, 0), ARENA, ARENA, fill=False, color=MUTED, lw=1.5))
ax.plot(*P[sl].T, color=WAKE, lw=2)
ax.plot(*Y_m[sl].T, color=MAP, lw=1.8)
ax.set(xlim=(-0.08, ARENA + 0.08), ylim=(-0.08, ARENA + 0.08), aspect="equal",
       xticks=[0, 0.5, 1, 1.5], yticks=[0, 0.5, 1, 1.5], xlabel="x (m)", ylabel="y (m)")
save(fig, "s11_waking_map.png")

dgms = map_topology(X)
fig, ax = plt.subplots(figsize=(5.4, 5))
hi = max(d[np.isfinite(d)].max() for d in dgms) * 1.05
ax.plot([0, hi], [0, hi], color=MUTED, lw=1.2)
for dim, col in [(0, INK), (1, MAP)]:
    d = dgms[dim][np.isfinite(dgms[dim][:, 1])]
    ax.scatter(d[:, 0], d[:, 1], s=22, color=col, lw=0, zorder=2)
ax.set(xlim=(0, hi), ylim=(0, hi), aspect="equal", xlabel="birth", ylabel="death")
save(fig, "s11_persistence.png")

print(f"median error {np.median(err) * 100:.1f} cm;", sorted(p.name for p in OUT.glob("s11_*.png")))

"""Animated GIFs for the presentation.

  anim_01_path_spikes.gif   the rat runs; each time one of 6 highlighted cells spikes, a dot appears
                            at the rat's position -> spikes pile up where each cell's field is.
  anim_02_order_complex.gif each cell is a node at the spot where it fires; links are added from the
                            most to the least correlated pair (C_ij, wake); groups of 3 fully linked
                            cells (cliques) are filled in. Counter: edge density rho and loops beta_1.
  anim_02_order_complex_final.png  last frame as a still image.

Run:  uv run python src/animations.py
"""

import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection, PolyCollection

sys.path.insert(0, str(Path(__file__).parent))
from betti import RHO, betti_curves
from correlations import correlation_matrix
from simulate import ARENA, DT, load_simulation

INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
CELL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
EDGE, NEW_EDGE, FILL = "#9a998f", "#eb6834", "#2a78d6"

sim = load_simulation("data/simulation_seed0.npz")
path, spikes, fields = sim["path_wake"], sim["wake"], sim["fields"]


def arena_axes(ax):
    ax.add_patch(plt.Rectangle((0, 0), ARENA, ARENA, fill=False, color=MUTED, lw=1.5))
    ax.set(xlim=(-0.03, ARENA + 0.03), ylim=(-0.03, ARENA + 0.03), aspect="equal", xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ---------------------------------------------------------------- GIF 1: path + spikes
def pick_cells(k=6, margin=0.2, min_sep=0.35):
    c = fields.centres
    ok = np.flatnonzero(np.all((c > margin) & (c < ARENA - margin), axis=1))
    chosen = []
    for i in ok:
        if all(np.linalg.norm(c[i] - c[j]) > min_sep for j in chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    return chosen


def gif_path_spikes(out="figures/checkins/anim_01_path_spikes.gif", seconds=120, step_s=0.5, fps=24):
    cells = pick_cells()
    n_end = int(seconds / DT)
    frames = np.arange(int(step_s / DT), n_end + 1, int(step_s / DT))
    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    fig.subplots_adjust(0.02, 0.02, 0.98, 0.98)
    arena_axes(ax)
    done_line, = ax.plot([], [], color=GRID, lw=0.8, zorder=0)
    trail, = ax.plot([], [], color=MUTED, lw=1.5, zorder=1)
    rat, = ax.plot([], [], "o", color=INK, ms=8, zorder=4)
    dots = [ax.scatter([], [], s=14, color=col, zorder=3) for col in CELL_COLORS[: len(cells)]]
    clock = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=11, color=INK)

    def update(t):
        done_line.set_data(*path[:t].T)
        trail.set_data(*path[max(0, t - int(5 / DT)):t].T)
        rat.set_data([path[t - 1, 0]], [path[t - 1, 1]])
        for d, c in zip(dots, cells):
            d.set_offsets(path[:t][spikes[:t, c]])
        clock.set_text(f"t = {t * DT:.0f} s")
        return [done_line, trail, rat, clock, *dots]

    anim = FuncAnimation(fig, update, frames=list(frames) + [frames[-1]] * fps * 2, blit=False)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return cells


# ---------------------------------------------------------------- GIF 2: order complex
def gif_order_complex(out="figures/checkins/anim_02_order_complex.gif", rho_max=0.20, n_frames=60, fps=12):
    C = correlation_matrix(spikes)
    N = len(C)
    # node = where the cell fires: spike-weighted mean of the rat's position
    nodes = (spikes.T.astype(float) @ path) / spikes.sum(axis=0)[:, None]
    iu = np.triu_indices(N, 1)
    order = np.argsort(-C[iu])                           # pairs, most correlated first
    pairs = np.column_stack([iu[0][order], iu[1][order]])
    beta1 = betti_curves(C)[0]                           # beta_1 on the RHO grid

    n_total = len(pairs)
    edge_counts = np.unique(np.linspace(0, rho_max * n_total, n_frames).astype(int))

    fig, ax = plt.subplots(figsize=(5.4, 5.4), dpi=100)
    fig.subplots_adjust(0.02, 0.02, 0.98, 0.98)
    arena_axes(ax)
    ax.plot(*path[: int(300 / DT)].T, color=GRID, lw=0.4, zorder=0, alpha=0.6)
    tri_coll = PolyCollection([], facecolor="#cde2fb", edgecolor="none", zorder=1)
    edge_coll = LineCollection([], color=EDGE, lw=0.8, zorder=2)
    new_coll = LineCollection([], color=NEW_EDGE, lw=2, zorder=3)
    for coll in (tri_coll, edge_coll, new_coll):
        ax.add_collection(coll)
    ax.scatter(*nodes.T, s=28, color=INK, zorder=4, edgecolor="white", linewidth=0.8)
    label = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=11, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))

    def update(fi):
        k = edge_counts[fi]
        prev = edge_counts[fi - 1] if fi > 0 else 0
        E = pairs[:k]
        adj = np.zeros((N, N), bool)
        adj[E[:, 0], E[:, 1]] = adj[E[:, 1], E[:, 0]] = True
        tris = [(a, b, c) for a, b in E for c in np.flatnonzero(adj[a] & adj[b]) if c > max(a, b)]
        tri_coll.set_verts([nodes[list(t)] for t in tris])
        edge_coll.set_segments([nodes[[a, b]] for a, b in E])
        new_coll.set_segments([nodes[[a, b]] for a, b in pairs[prev:k]])
        rho = k / n_total
        b1 = int(beta1[np.argmin(np.abs(RHO - rho))])
        label.set_text(f"ρ = {rho:.2f}   loops β₁ = {b1}")
        return [tri_coll, edge_coll, new_coll, label]

    frames = list(range(len(edge_counts))) + [len(edge_counts) - 1] * fps * 2
    FuncAnimation(fig, update, frames=frames, blit=False).save(out, writer=PillowWriter(fps=fps))
    update(len(edge_counts) - 1)
    new_coll.set_segments([])
    fig.savefig(out.replace(".gif", "_final.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print("cells in GIF 1:", gif_path_spikes())
    gif_order_complex()
    print("done")

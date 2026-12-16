"""Side-by-side order-complex GIFs (all panels advance at the same edge density rho).

  anim_03_conditions.gif   wake | REM-same | REM-remapped, nodes at each cell's WAKING spot.
                           Loop counters stay alike (what clique topology sees, H1);
                           REM-remapped looks scrambled on the waking map (what Part 2 sees, H2).
  anim_04_redrawn.gif      REM-remapped twice: nodes at waking spots vs at remapped spots.
                           Same links, same counter; only the drawing differs.
  (+ _final.png still of the last frame for each)

Run:  uv run python src/animations_compare.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection, PolyCollection

sys.path.insert(0, str(Path(__file__).parent))
from betti import RHO, betti_curves
from correlations import correlation_matrix
from simulate import ARENA, load_simulation

INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
EDGE, NEW_EDGE, FILL = "#9a998f", "#eb6834", "#cde2fb"


def spots(spikes, path):
    """Where each cell fires: spike-weighted mean of the rat's position."""
    return (spikes.T.astype(float) @ path) / spikes.sum(axis=0)[:, None]


def multi_panel_gif(panels, out, rho_max=0.20, n_frames=60, fps=12):
    """panels: list of (title, C, node_positions)."""
    N = len(panels[0][1])
    iu = np.triu_indices(N, 1)
    n_total = len(iu[0])
    edge_counts = np.unique(np.linspace(0, rho_max * n_total, n_frames).astype(int))

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5.4), dpi=100)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.92, wspace=0.04)
    state = []
    for ax, (title, C, nodes) in zip(axes, panels):
        order = np.argsort(-C[iu])
        pairs = np.column_stack([iu[0][order], iu[1][order]])
        beta1 = betti_curves(C)[0]
        ax.add_patch(plt.Rectangle((0, 0), ARENA, ARENA, fill=False, color=MUTED, lw=1.5))
        ax.set(xlim=(-0.03, ARENA + 0.03), ylim=(-0.03, ARENA + 0.03), aspect="equal", xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=14, color=INK, loc="left")
        tri = PolyCollection([], facecolor=FILL, edgecolor="none", zorder=1)
        edges = LineCollection([], color=EDGE, lw=0.8, zorder=2)
        new = LineCollection([], color=NEW_EDGE, lw=2, zorder=3)
        for c in (tri, edges, new):
            ax.add_collection(c)
        ax.scatter(*nodes.T, s=26, color=INK, zorder=4, edgecolor="white", linewidth=0.8)
        label = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=12, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
        state.append((pairs, beta1, nodes, tri, edges, new, label))

    def update(fi):
        k = edge_counts[fi]
        prev = edge_counts[fi - 1] if fi > 0 else 0
        artists = []
        for pairs, beta1, nodes, tri, edges, new, label in state:
            E = pairs[:k]
            adj = np.zeros((N, N), bool)
            adj[E[:, 0], E[:, 1]] = adj[E[:, 1], E[:, 0]] = True
            tris = [(a, b, c) for a, b in E for c in np.flatnonzero(adj[a] & adj[b]) if c > max(a, b)]
            tri.set_verts([nodes[list(t)] for t in tris])
            edges.set_segments([nodes[[a, b]] for a, b in E])
            new.set_segments([nodes[[a, b]] for a, b in pairs[prev:k]])
            rho = k / n_total
            label.set_text(f"ρ = {rho:.2f}   loops β₁ = {int(beta1[np.argmin(np.abs(RHO - rho))])}")
            artists += [tri, edges, new, label]
        return artists

    frames = list(range(len(edge_counts))) + [len(edge_counts) - 1] * fps * 3
    FuncAnimation(fig, update, frames=frames, blit=False).save(out, writer=PillowWriter(fps=fps))
    update(len(edge_counts) - 1)
    for s in state:
        s[5].set_segments([])
    fig.savefig(out.replace(".gif", "_final.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sim = load_simulation("data/simulation_seed0.npz")
    C = {k: correlation_matrix(sim[k]) for k in ["wake", "rem_same", "rem_remapped"]}
    wake_spots = spots(sim["wake"], sim["path_wake"])
    remap_spots = spots(sim["rem_remapped"], sim["path_rem"])

    multi_panel_gif([("wake", C["wake"], wake_spots),
                     ("REM-same", C["rem_same"], wake_spots),
                     ("REM-remapped", C["rem_remapped"], wake_spots)],
                    "figures/checkins/anim_03_conditions.gif")
    multi_panel_gif([("REM-remapped, drawn at WAKING spots", C["rem_remapped"], wake_spots),
                     ("REM-remapped, drawn at REMAPPED spots", C["rem_remapped"], remap_spots)],
                    "figures/checkins/anim_04_redrawn.gif")
    print("done")

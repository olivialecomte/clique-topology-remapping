"""Part 2, Step 4: build the waking map from spikes alone (no positions used), then check it.

Pipeline
  1. Bin wake spikes in 250 ms bins -> one vector of 60 spike counts per bin ("population vector").
  2. Smooth each cell's counts over time (Gaussian, sigma 0.5 s), square-root, scale each vector to length 1.
  3. Isomap (15 neighbours) -> 2D coordinates for every bin = the waking map.
  4. Topology check: ripser on 400 bins -> the map should be one flat sheet (one H0 component,
     no long-lived H1 loop), like the square arena.
  5. Ground truth: Procrustes (rotation, reflection, scaling, shift) aligns the map to the true
     mean position of each bin -> error in cm.  Positions are used ONLY here, for checking.

Run:  uv run python src/waking_map.py   -> figures/checkins/08_waking_map.png
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import procrustes
from sklearn.manifold import Isomap

sys.path.insert(0, str(Path(__file__).parent))
from simulate import ARENA, DT, load_simulation

BIN_S = 0.25        # bin length [s]
SMOOTH_S = 0.5      # temporal smoothing [s]
N_NEIGHBORS = 15    # Isomap neighbourhood size


def population_vectors(spikes, bin_s=BIN_S, smooth_s=SMOOTH_S, dt=DT):
    """(n_bins, n_cells) smoothed, square-rooted, unit-length spike-count vectors."""
    K = int(round(bin_s / dt))
    n = spikes.shape[0] // K
    X = spikes[: n * K].reshape(n, K, -1).sum(axis=1).astype(float)
    X = gaussian_filter1d(X, smooth_s / bin_s, axis=0)       # rat moves slowly: neighbouring bins share info
    X = np.sqrt(X)                                           # tames Poisson noise of high counts
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)  # compare patterns, not overall activity


def bin_positions(path, bin_s=BIN_S, dt=DT):
    """True mean position in each bin (for checking only)."""
    K = int(round(bin_s / dt))
    n = path.shape[0] // K
    return path[: n * K].reshape(n, K, 2).mean(axis=1)


def build_map(X, n_neighbors=N_NEIGHBORS):
    """Fit Isomap on the wake vectors. Returns the fitted model and the 2D map coordinates."""
    iso = Isomap(n_neighbors=n_neighbors, n_components=2)
    return iso, iso.fit_transform(X)


def align_to_truth(Y, P):
    """Procrustes: best rotation/reflection/scale/shift of Y onto P. Returns aligned Y [m] and errors [m]."""
    m1, m2, _ = procrustes(P, Y)                    # both standardised to centre 0, norm 1
    scale = np.linalg.norm(P - P.mean(axis=0))
    Y_m = m2 * scale + P.mean(axis=0)
    return Y_m, np.linalg.norm(Y_m - P, axis=1)


def map_topology(X, n_points=400, seed=0):
    """Persistence diagrams (H0, H1) of a random subsample of the population vectors."""
    from ripser import ripser
    idx = np.random.default_rng(seed).choice(len(X), n_points, replace=False)
    return ripser(X[idx], maxdim=1)["dgms"]


def figure(Y, P, Y_m, err, dgms, out="figures/checkins/08_waking_map.png"):
    import matplotlib.pyplot as plt

    INK, MUTED, BLUE, ORANGE = "#1a1a19", "#6b6a63", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4), constrained_layout=True)

    # (a) the raw map, coloured by true x (colour is only for checking; Isomap never saw it)
    sc = ax[0].scatter(*Y.T, c=P[:, 0], cmap="viridis", s=3, lw=0)
    fig.colorbar(sc, ax=ax[0]).ax.set_title("true x [m]", fontsize=8)
    ax[0].set(xlabel="Isomap 1", ylabel="Isomap 2", aspect="equal")
    ax[0].set_title("(a) waking map from spikes only\n(colour = true x, for checking)", loc="left", color=INK)

    # (b) same, coloured by true y
    sc = ax[1].scatter(*Y.T, c=P[:, 1], cmap="viridis", s=3, lw=0)
    fig.colorbar(sc, ax=ax[1]).ax.set_title("true y [m]", fontsize=8)
    ax[1].set(xlabel="Isomap 1", ylabel="Isomap 2", aspect="equal")
    ax[1].set_title("(b) same map, colour = true y", loc="left", color=INK)

    # (c) after Procrustes: decoded vs true positions for 2 min of running
    sl = slice(0, int(120 / BIN_S))
    ax[2].plot(*P[sl].T, color=BLUE, lw=1.2, label="true path")
    ax[2].plot(*Y_m[sl].T, color=ORANGE, lw=1, label="map (aligned)")
    ax[2].add_patch(plt.Rectangle((0, 0), ARENA, ARENA, fill=False, color=MUTED))
    ax[2].set(xlim=(-0.1, ARENA + 0.1), ylim=(-0.1, ARENA + 0.1), aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax[2].legend(frameon=False, fontsize=8, loc="upper right")
    ax[2].set_title(f"(c) aligned to truth (first 2 min)\nmedian error {np.median(err)*100:.0f} cm",
                    loc="left", color=INK)

    # (d) persistence diagram: one sheet, no loop
    for dim, col, lab in [(0, BLUE, "H0 (pieces)"), (1, ORANGE, "H1 (loops)")]:
        d = dgms[dim][np.isfinite(dgms[dim][:, 1])]
        ax[3].scatter(d[:, 0], d[:, 1], s=10, color=col, label=lab, lw=0)
    hi = max(d[np.isfinite(d)].max() for d in dgms) * 1.05
    ax[3].plot([0, hi], [0, hi], color=MUTED, lw=1)
    ax[3].set(xlabel="birth", ylabel="death", xlim=(0, hi), ylim=(0, hi), aspect="equal")
    ax[3].legend(frameon=False, fontsize=8, loc="lower right")
    ax[3].set_title("(d) persistence (400 bins)\nall H1 points near diagonal = no real loop", loc="left", color=INK)

    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    sim = load_simulation("data/simulation_seed0.npz")
    X = population_vectors(sim["wake"])
    P = bin_positions(sim["path_wake"])
    iso, Y = build_map(X)
    Y_m, err = align_to_truth(Y, P)
    dgms = map_topology(X)
    figure(Y, P, Y_m, err, dgms)

    life1 = dgms[1][:, 1] - dgms[1][:, 0]
    print(f"bins: {len(X)} x {X.shape[1]} cells")
    print(f"position error after Procrustes: median {np.median(err)*100:.1f} cm, 90th pct {np.percentile(err, 90)*100:.1f} cm")
    print(f"H0: {np.sum(~np.isfinite(dgms[0][:, 1]))} infinite component(s)")
    print(f"H1: {len(life1)} bars, longest lifetimes {np.round(np.sort(life1)[::-1][:3], 3)}, "
          f"H0 longest finite {np.round(np.sort(np.diff(dgms[0][np.isfinite(dgms[0][:,1])], axis=1).ravel())[-1], 3)}")

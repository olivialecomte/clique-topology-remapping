"""Pairwise correlation matrix C_ij of Giusti et al. (2015), Methods / Supp. Fig. 3.

    C_ij = max(n_ij, n_ji) / (r_i r_j T tau_max)

n_ij = number of pairs (spike of i at step t, spike of j at step t + k) with 0 <= k < K,
K = tau_max / dt.  The denominator is the number of such pairs expected for independent cells.

Run:  uv run python src/correlations.py   -> figures/checkins/02_correlations_check.png
"""

import numpy as np

from simulate import ARENA, DT, load_simulation


def pair_counts(spikes, tau_max=1.0, dt=DT):
    """n[i, j] = number of (spike of i, later spike of j within tau_max) pairs.

    spikes: (n_steps, n_cells) array of 0/1.
    Trick: W[t, j] = number of spikes of j in the window [t, t + K). Then
    n[i, j] = sum_t spikes[t, i] * W[t, j]  =  (spikes.T @ W)[i, j].
    """
    s = spikes.astype(np.int64)
    K = int(round(tau_max / dt))
    csum = np.vstack([np.zeros((1, s.shape[1]), np.int64), np.cumsum(s, axis=0)])
    n_steps = s.shape[0]
    end = np.minimum(np.arange(n_steps) + K, n_steps)
    W = csum[end] - csum[:n_steps]                 # spikes of each cell in [t, t+K)
    return s.T @ W


def correlation_matrix(spikes, tau_max=1.0, dt=DT):
    """Giusti et al.'s normalised cross-correlation C (symmetric, diagonal = nan)."""
    n = pair_counts(spikes, tau_max, dt)
    T = spikes.shape[0] * dt
    counts = spikes.sum(axis=0)                    # n_i
    rates = counts / T                             # r_i = n_i / T
    expected = np.outer(rates, rates) * T * tau_max
    C = np.maximum(n, n.T) / expected
    np.fill_diagonal(C, np.nan)
    return C


def field_distances(centres):
    """Euclidean distance between field centres, (n_cells, n_cells)."""
    return np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=2)


# ---------------------------------------------------------------- checks
def brute_force_pair_count(spikes, i, j, tau_max=1.0, dt=DT):
    """Slow, obvious version for one pair, to verify pair_counts."""
    ti = np.flatnonzero(spikes[:, i])
    tj = np.flatnonzero(spikes[:, j])
    K = int(round(tau_max / dt))
    return sum(np.sum((tj >= t) & (tj < t + K)) for t in ti)


def check_figure(sim, out="figures/checkins/02_correlations_check.png"):
    import matplotlib.pyplot as plt
    from pathlib import Path

    INK, MUTED = "#1a1a19", "#6b6a63"
    SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})

    D = field_distances(sim["fields"].centres)
    iu = np.triu_indices_from(D, k=1)               # each pair once
    Cs = {k: correlation_matrix(sim[k]) for k in ["wake", "rem_same", "rem_remapped"]}

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)

    # (a) wake matrix, cells ordered by field-centre x coordinate so neighbours sit together
    order = np.argsort(sim["fields"].centres[:, 0])
    im = ax[0].imshow(Cs["wake"][np.ix_(order, order)], cmap="Blues", vmin=0,
                      vmax=np.nanpercentile(Cs["wake"], 99))
    fig.colorbar(im, ax=ax[0]).ax.set_title("$C_{ij}$", fontsize=9)
    ax[0].set(xlabel="cell (sorted by field x)", ylabel="cell (sorted by field x)")
    ax[0].set_title("(a) wake $C_{ij}$", loc="left", color=INK)

    # (b) C vs distance between the cells' (original) field centres
    for k, (name, lab) in enumerate([("wake", "wake"), ("rem_same", "REM-same"),
                                     ("rem_remapped", "REM-remapped")]):
        ax[1].scatter(D[iu], Cs[name][iu], s=4, alpha=0.5, color=SERIES[k], label=lab, lw=0)
    ax[1].axhline(1, color=MUTED, lw=1, ls="--")
    ax[1].text(1.95, 1.05, "C = 1 (chance)", ha="right", va="bottom", color=MUTED, fontsize=8)
    ax[1].set(xlabel="distance between ORIGINAL field centres [m]", ylabel="$C_{ij}$", xlim=(0, 2))
    ax[1].legend(frameon=False, markerscale=3)
    ax[1].set_title("(b) correlation vs original field distance", loc="left", color=INK)

    # (c) REM-remapped against the distance of the fields the cells have AFTER remapping
    D_remap = field_distances(sim["fields_remapped"].centres)
    ax[2].scatter(D_remap[iu], Cs["rem_remapped"][iu], s=4, alpha=0.5, color=SERIES[2], lw=0)
    ax[2].axhline(1, color=MUTED, lw=1, ls="--")
    ax[2].set(xlabel="distance between REMAPPED field centres [m]", ylabel="$C_{ij}$", xlim=(0, 2))
    ax[2].set_title("(c) REM-remapped vs remapped field distance", loc="left", color=INK)

    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    return Cs


if __name__ == "__main__":
    sim = load_simulation("data/simulation_seed0.npz")

    # 1) fast counting == slow obvious counting, on a few pairs
    for i, j in [(0, 1), (2, 3), (5, 40), (17, 17)]:
        fast = pair_counts(sim["wake"])[i, j]
        slow = brute_force_pair_count(sim["wake"], i, j)
        print(f"pair ({i:2d},{j:2d}): fast {fast:6d}  slow {slow:6d}  {'OK' if fast == slow else 'MISMATCH'}")

    Cs = check_figure(sim)
    for name, C in Cs.items():
        v = C[np.triu_indices_from(C, 1)]
        print(f"{name:13s}: C min {v.min():.2f}  median {np.median(v):.2f}  max {v.max():.2f}")

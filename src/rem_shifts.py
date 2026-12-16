"""Part 2, Step 5: place REM activity on the waking map and measure how far each cell moves (H2).

  1. Waking map from wake spikes (src/waking_map.py). One Procrustes transform, fitted on WAKE only,
     converts map coordinates to metres; the same transform is applied to every condition.
  2. REM bins are placed on the waking map with Isomap.transform (no refitting).
  3. Cell spot = spike-weighted mean map position of the bins the cell fired in.
     Decoded shift_i = | REM spot_i - wake spot_i |.
  4. Ground truth: the same spots computed from the TRUE positions -> true shift.
  5. Relabel control: compare each cell's REM spot with a RANDOM other cell's wake spot
     -> the shift expected if REM had nothing to do with the waking map.

Run:  uv run python src/rem_shifts.py   -> figures/checkins/09_rem_shifts.png
"""

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from simulate import load_simulation
from waking_map import BIN_S, bin_positions, build_map, population_vectors

DT = 0.01


def bin_counts(spikes, bin_s=BIN_S, dt=DT):
    K = int(round(bin_s / dt))
    n = spikes.shape[0] // K
    return spikes[: n * K].reshape(n, K, -1).sum(axis=1).astype(float)


def fit_alignment(Y, P):
    """Similarity transform (rotation/reflection, scale, shift) taking map coords Y to metres P."""
    mY, mP = Y.mean(0), P.mean(0)
    R, _ = orthogonal_procrustes(Y - mY, P - mP)
    s = np.trace((P - mP).T @ ((Y - mY) @ R)) / np.sum((Y - mY) ** 2)
    return lambda Z: s * (Z - mY) @ R + mP


def cell_spots(counts, positions):
    """Spike-weighted mean position per cell, (n_cells, 2)."""
    return (counts.T @ positions) / counts.sum(axis=0)[:, None]


def analyse(sim, rng):
    Xw = population_vectors(sim["wake"])
    Pw = bin_positions(sim["path_wake"])
    iso, Yw = build_map(Xw)
    to_m = fit_alignment(Yw, Pw)                       # fitted on wake only

    out = {}
    wake_dec = cell_spots(bin_counts(sim["wake"]), to_m(Yw))
    wake_true = cell_spots(bin_counts(sim["wake"]), Pw)
    out["wake_dec"], out["wake_true"] = wake_dec, wake_true
    for cond in ["rem_same", "rem_remapped"]:
        Y = iso.transform(population_vectors(sim[cond]))
        counts = bin_counts(sim[cond])
        dec = cell_spots(counts, to_m(Y))
        true = cell_spots(counts, bin_positions(sim["path_rem"]))
        out[cond] = {
            "dec_spot": dec,
            "decoded": np.linalg.norm(dec - wake_dec, axis=1),
            "true": np.linalg.norm(true - wake_true, axis=1),
            # relabel control: each cell's REM spot vs a random OTHER cell's wake spot (100 permutations)
            "control": np.concatenate([np.linalg.norm(dec - wake_dec[rng.permutation(len(dec))], axis=1)
                                       for _ in range(100)]),
        }
    return out


def figure(res, out="figures/checkins/09_rem_shifts.png"):
    import matplotlib.pyplot as plt

    INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
    COL = {"rem_same": "#eb6834", "rem_remapped": "#1baf7a"}
    LAB = {"rem_same": "REM-same", "rem_remapped": "REM-remapped"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6), constrained_layout=True)

    # (a, b) arrows from wake spot to REM spot on the (aligned) waking map
    for a, cond in zip(ax[:2], ["rem_same", "rem_remapped"]):
        w, r = res["wake_dec"], res[cond]["dec_spot"]
        a.scatter(*w.T, s=14, color=MUTED, label="wake spot", zorder=2)
        for i in range(len(w)):
            a.annotate("", r[i], w[i], arrowprops=dict(arrowstyle="->", color=COL[cond], lw=0.9, alpha=0.8))
        a.add_patch(plt.Rectangle((0, 0), 1.5, 1.5, fill=False, color=GRID))
        a.set(xlim=(-0.15, 1.65), ylim=(-0.15, 1.65), aspect="equal", xlabel="x [m]", ylabel="y [m]")
        a.legend(frameon=False, fontsize=8, loc="upper right")
        a.set_title(f"({'ab'[ax.tolist().index(a)]}) {LAB[cond]}: wake spot → REM spot\n"
                    f"median decoded shift {np.median(res[cond]['decoded'])*100:.0f} cm", loc="left", color=INK)

    # (c) decoded vs true shift per cell
    for cond in ["rem_same", "rem_remapped"]:
        ax[2].scatter(res[cond]["true"] * 100, res[cond]["decoded"] * 100, s=14, color=COL[cond], label=LAB[cond])
    ax[2].plot([0, 160], [0, 160], color=MUTED, ls="--", lw=1)
    ax[2].text(150, 155, "decoded = true", ha="right", fontsize=8, color=MUTED)
    allt = np.concatenate([res[c]["true"] for c in COL]); alld = np.concatenate([res[c]["decoded"] for c in COL])
    ax[2].set(xlim=(0, 160), ylim=(0, 160), aspect="equal", xlabel="true shift [cm]", ylabel="decoded shift [cm]")
    ax[2].legend(frameon=False, fontsize=8, loc="upper left")
    ax[2].set_title(f"(c) decoded vs true shift per cell\nSpearman {spearmanr(allt, alld)[0]:.2f}, "
                    f"mean |error| {np.mean(np.abs(alld - allt))*100:.0f} cm", loc="left", color=INK)

    # (d) distributions vs relabel control
    data = [res["rem_same"]["decoded"], res["rem_remapped"]["decoded"],
            np.concatenate([res[c]["control"] for c in COL])]
    bp = ax[3].boxplot([d * 100 for d in data], widths=0.5, patch_artist=True,
                       medianprops=dict(color=INK), flierprops=dict(markersize=3, markeredgecolor=MUTED))
    for patch, c in zip(bp["boxes"], [COL["rem_same"], COL["rem_remapped"], GRID]):
        patch.set(facecolor=c, edgecolor=MUTED, alpha=0.8)
    ax[3].set_xticks([1, 2, 3], ["REM-same", "REM-remapped", "relabel\ncontrol"])
    ax[3].set(ylabel="decoded shift [cm]")
    ax[3].set_title("(d) shift per cell vs relabel control", loc="left", color=INK)

    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    sim = load_simulation("data/simulation_seed0.npz")
    res = analyse(sim, np.random.default_rng(0))
    figure(res)
    for cond in ["rem_same", "rem_remapped"]:
        r = res[cond]
        print(f"{cond:13s} decoded median {np.median(r['decoded'])*100:5.1f} cm | true median {np.median(r['true'])*100:5.1f} cm"
              f" | control median {np.median(r['control'])*100:5.1f} cm | Spearman dec~true {spearmanr(r['true'], r['decoded'])[0]:.2f}")

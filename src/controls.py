"""Control matrices and Giusti et al.'s significance test.

Geometric controls: N i.i.d. uniform points in [0,1]^d, C_ij = -|p_i - p_j|.  d = N (= 60) is the
most lenient geometric reference (N points always fit in N-1 dimensions; Betti curves grow with d).
Shuffled controls: off-diagonal entries randomly permuted -> all geometry destroyed.

Because only the RANKING of C enters the Betti curves, a shuffled matrix is just a random ordering
of the N(N-1)/2 pairs. Its Betti curves therefore depend only on N, not on which matrix was
shuffled, so the shuffled controls are computed once and reused for all conditions.

Test (Giusti et al., Methods): beta_bar_m is "non-geometric" (p < 0.05) if it lies above the top
whisker Q3 + 1.5 (Q3 - Q1) of the d = N geometric controls.

Run:  uv run python src/controls.py   -> data/controls_N60.npz, figures/checkins/04_controls.png
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).parent))
from betti import DIMS, RHO, RHO_MAX, betti_curves, integrated_betti

N_GEOMETRIC = 100     # Giusti et al.: 100 geometric controls
N_SHUFFLED = 1000     # Giusti et al.: 1000 shuffled controls


def geometric_matrix(rng, N, d):
    return -squareform(pdist(rng.uniform(size=(N, d))))


def shuffled_matrix(rng, N):
    """Random ordering of all pairs (equivalent to permuting the off-diagonal entries of any C)."""
    iu = np.triu_indices(N, 1)
    M = np.zeros((N, N))
    M[iu] = rng.permutation(len(iu[0]))
    return M + M.T


def control_curves(rng, N, kind, n, d=None):
    """Betti curves of n control matrices, shape (n, len(DIMS), len(RHO))."""
    make = (lambda: geometric_matrix(rng, N, d)) if kind == "geometric" else (lambda: shuffled_matrix(rng, N))
    return np.array([betti_curves(make()) for _ in range(n)])


def top_whisker(values):
    """Q3 + 1.5 (Q3 - Q1), computed per Betti dimension. values: (n_controls, n_dims)."""
    q1, q3 = np.percentile(values, [25, 75], axis=0)
    return q3 + 1.5 * (q3 - q1)


def compute_controls(N=60, seed=12345, path=None):
    rng = np.random.default_rng(seed)
    geo = control_curves(rng, N, "geometric", N_GEOMETRIC, d=N)
    shuf = control_curves(rng, N, "shuffled", N_SHUFFLED)
    if path:
        Path(path).parent.mkdir(exist_ok=True)
        np.savez_compressed(path, N=N, seed=seed, rho=RHO, geometric=geo, shuffled=shuf)
    return geo, shuf


def load_controls(path="data/controls_N60.npz"):
    d = np.load(path)
    return d["geometric"], d["shuffled"]


# ---------------------------------------------------------------- figure
def check_figure(sim, geo, shuf, out="figures/checkins/04_controls.png"):
    import matplotlib.pyplot as plt
    from correlations import correlation_matrix

    INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
    SERIES = {"wake": "#2a78d6", "rem_same": "#eb6834", "rem_remapped": "#1baf7a"}
    LABEL = {"wake": "wake", "rem_same": "REM-same", "rem_remapped": "REM-remapped"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})

    data = {k: betti_curves(correlation_matrix(sim[k])) for k in SERIES}
    bbar = {k: integrated_betti(c) for k, c in data.items()}
    geo_b = np.array([integrated_betti(c) for c in geo])          # (100, 3)
    shuf_b = np.array([integrated_betti(c) for c in shuf])        # (1000, 3)
    whisk = top_whisker(geo_b)

    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for k, m in enumerate(DIMS):
        # top row: Betti curves, geometric band (5-95 %) and data
        lo, hi = np.percentile(geo[:, k], [5, 95], axis=0)
        a = ax[0, k]
        a.fill_between(RHO, lo, hi, color=GRID, lw=0, label="geometric d = N (5–95 %)")
        a.plot(RHO, geo[:, k].mean(0), color=MUTED, lw=1, ls="--", label="geometric mean")
        for name, c in data.items():
            a.plot(RHO, c[k], lw=1.6, color=SERIES[name], label=LABEL[name])
        a.text(0.98, 0.55, f"shuffled controls: mean peak {shuf[:, k].max(1).mean():.0f}\n(off this scale)",
               transform=a.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
        a.set(xlabel="edge density ρ", ylabel=f"$\\beta_{m}$", xlim=(0, RHO_MAX))
        a.set_title(f"({'abc'[k]}) $\\beta_{m}$ curves", loc="left", color=INK)

        # bottom row: integrated Betti, controls as box plots, data as points, log scale
        b = ax[1, k]
        floor = 1e-3                                                # log axis: show 0 at the floor
        bp = b.boxplot([np.maximum(geo_b[:, k], floor), np.maximum(shuf_b[:, k], floor)],
                       positions=[0, 1], widths=0.5, whis=1.5, patch_artist=True,
                       medianprops=dict(color=INK), flierprops=dict(markersize=3, markeredgecolor=MUTED))
        for patch in bp["boxes"]:
            patch.set(facecolor=GRID, edgecolor=MUTED)
        b.axhline(max(whisk[k], floor), color=MUTED, lw=1, ls=":")
        b.text(1.6, max(whisk[k], floor) * 1.15, "top whisker\n(geometric)", fontsize=7, color=MUTED, ha="center")
        for j, (name, v) in enumerate(bbar.items()):
            b.scatter(2 + 0.15 * (j - 1), max(v[k], floor), s=40, color=SERIES[name], zorder=3,
                      label=LABEL[name], edgecolor="white", linewidth=1)
        b.set_yscale("log")
        b.set_xticks([0, 1, 2], ["geometric\nd = N", "shuffled", "data\n(seed 0)"])
        b.set(ylabel=f"$\\bar\\beta_{m}$", xlim=(-0.6, 2.6))
        b.set_title(f"({'def'[k]}) integrated $\\beta_{m}$", loc="left", color=INK)
    ax[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    ax[1, 0].legend(frameon=False, fontsize=7, loc="center right")

    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    return bbar, geo_b, shuf_b, whisk


if __name__ == "__main__":
    import time
    from simulate import load_simulation

    path = "data/controls_N60.npz"
    if Path(path).exists():
        geo, shuf = load_controls(path)
        print(f"loaded controls from {path}")
    else:
        t = time.time()
        geo, shuf = compute_controls(N=60, path=path)
        print(f"computed {N_GEOMETRIC} geometric + {N_SHUFFLED} shuffled controls in {time.time() - t:.0f} s")

    sim = load_simulation("data/simulation_seed0.npz")
    bbar, geo_b, shuf_b, whisk = check_figure(sim, geo, shuf)

    print(f"\n{'':14s}{'beta1':>9s}{'beta2':>9s}{'beta3':>9s}")
    print(f"{'geo median':14s}" + "".join(f"{v:9.2f}" for v in np.median(geo_b, 0)))
    print(f"{'geo whisker':14s}" + "".join(f"{v:9.2f}" for v in whisk))
    print(f"{'shuf median':14s}" + "".join(f"{v:9.2f}" for v in np.median(shuf_b, 0)))
    for name, v in bbar.items():
        verdict = ["NON-geo" if v[k] > whisk[k] else "geo" for k in range(3)]
        print(f"{name:14s}" + "".join(f"{x:9.2f}" for x in v) + "   " + " / ".join(verdict))

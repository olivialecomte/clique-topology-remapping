"""Order complex and Betti curves (Giusti et al. 2015, clique topology).

Idea: add edges in decreasing order of C_ij; edge density rho = fraction of pairs added.
Trick: give ripser a "distance" D_ij = rho at which edge ij is added (its rank / number of pairs).
The Vietoris-Rips filtration of D is then exactly the clique complex of the order complex, and
ripser's threshold axis IS rho.  beta_m(rho) = number of dimension-m bars alive at rho.

Only the ranking of C is used, so any order-preserving transform of C gives the same curves.

Run:  uv run python src/betti.py   -> figures/checkins/03_betti_curves.png
"""

import numpy as np
from ripser import ripser

RHO_MAX = 0.6                         # Giusti et al. computed Betti curves up to rho = 0.6
RHO = np.linspace(0, RHO_MAX, 601)    # grid on which the curves are evaluated
DIMS = (1, 2, 3)


def rank_filtration(C):
    """D_ij = rho at which edge ij enters the order complex (highest C enters first)."""
    N = len(C)
    iu = np.triu_indices(N, 1)
    order = np.argsort(-C[iu], kind="stable")          # pair indices, highest C first
    rho = np.empty(len(order))
    rho[order] = np.arange(1, len(order) + 1) / len(order)
    D = np.zeros((N, N))
    D[iu] = rho
    return D + D.T


def betti_curves(C, rho=RHO, dims=DIMS):
    """beta_m(rho) for m in dims. Returns array of shape (len(dims), len(rho))."""
    D = rank_filtration(C)
    dgms = ripser(D, distance_matrix=True, maxdim=max(dims), thresh=rho.max())["dgms"]
    curves = []
    for m in dims:
        birth, death = dgms[m][:, 0], dgms[m][:, 1]          # death = inf if still alive at the end
        alive = (birth[:, None] <= rho[None, :]) & (rho[None, :] < death[:, None])
        curves.append(alive.sum(axis=0))
    return np.array(curves)


def integrated_betti(curves, rho=RHO):
    """beta_bar_m = integral of beta_m(rho) d rho over the computed range [0, RHO_MAX]."""
    return np.trapezoid(curves, rho, axis=1)


# ---------------------------------------------------------------- figure
def check_figure(sim, out="figures/checkins/03_betti_curves.png"):
    import matplotlib.pyplot as plt
    from pathlib import Path
    from correlations import correlation_matrix

    INK, MUTED = "#1a1a19", "#6b6a63"
    SERIES = {"wake": "#2a78d6", "rem_same": "#eb6834", "rem_remapped": "#1baf7a"}
    LABEL = {"wake": "wake", "rem_same": "REM-same", "rem_remapped": "REM-remapped"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})

    results = {}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for name in ["wake", "rem_same", "rem_remapped"]:
        curves = betti_curves(correlation_matrix(sim[name]))
        results[name] = (curves, integrated_betti(curves))
        for k, m in enumerate(DIMS):
            ax[k].plot(RHO, curves[k], lw=2, color=SERIES[name], label=LABEL[name])
    for k, m in enumerate(DIMS):
        ax[k].set(xlabel="edge density ρ", ylabel=f"$\\beta_{m}$", xlim=(0, RHO_MAX))
        ax[k].set_title(f"({'abc'[k]}) $\\beta_{m}$", loc="left", color=INK)
    ax[0].legend(frameon=False)

    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    return results


if __name__ == "__main__":
    import sys, time
    sys.path.insert(0, "src")
    from simulate import load_simulation
    from correlations import correlation_matrix

    sim = load_simulation("data/simulation_seed0.npz")

    # check 1: an order-preserving transform of C gives identical curves
    C = correlation_matrix(sim["wake"])
    same = np.array_equal(betti_curves(C), betti_curves(np.log(C)))
    print(f"log(C) gives identical Betti curves: {same}")

    t = time.time()
    results = check_figure(sim)
    print(f"Betti curves for 3 conditions: {time.time() - t:.1f} s")
    print("integrated Betti (beta1, beta2, beta3):")
    for name, (_, bbar) in results.items():
        print(f"  {name:13s} " + "  ".join(f"{b:6.3f}" for b in bbar))

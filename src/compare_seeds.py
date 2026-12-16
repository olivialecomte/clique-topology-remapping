"""H1 across many simulated rats (seeds): can clique topology tell REM-same from REM-remapped?

For each seed: simulate the three conditions, compute C, Betti curves and integrated Betti values,
and apply Giusti's top-whisker test against the saved geometric controls.
Paired comparison per seed (same path B and same cells in both REM conditions):
    REM-remapped - REM-same   (the question of H1)
    REM-same     - wake       (reference: two conditions known to share one map)
Wilcoxon signed-rank test on each set of differences.

Run:  uv run python src/compare_seeds.py   -> data/seeds_results.npz, figures/checkins/05_seeds_comparison.png
"""

import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from betti import DIMS, betti_curves, integrated_betti
from controls import load_controls, top_whisker
from correlations import correlation_matrix
from simulate import simulate_conditions

N_SEEDS = 50
CONDITIONS = ["wake", "rem_same", "rem_remapped"]
LABEL = {"wake": "wake", "rem_same": "REM-same", "rem_remapped": "REM-remapped"}


def run_seeds(n_seeds=N_SEEDS, path="data/seeds_results.npz"):
    """bbar[cond]: array (n_seeds, 3) of integrated Betti values."""
    bbar = {c: np.zeros((n_seeds, len(DIMS))) for c in CONDITIONS}
    t = time.time()
    for s in range(n_seeds):
        sim = simulate_conditions(seed=s)
        for c in CONDITIONS:
            bbar[c][s] = integrated_betti(betti_curves(correlation_matrix(sim[c])))
        if (s + 1) % 10 == 0:
            print(f"  {s + 1}/{n_seeds} seeds done ({time.time() - t:.0f} s)", flush=True)
    np.savez_compressed(path, seeds=np.arange(n_seeds), **bbar)
    return bbar


def load_seeds(path="data/seeds_results.npz"):
    d = np.load(path)
    return {c: d[c] for c in CONDITIONS}


def figure(bbar, whisk, out="figures/checkins/05_seeds_comparison.png"):
    import matplotlib.pyplot as plt

    INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
    SERIES = {"wake": "#2a78d6", "rem_same": "#eb6834", "rem_remapped": "#1baf7a"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    rng = np.random.default_rng(0)
    n = len(bbar["wake"])
    diffs = {"REM-same − wake": bbar["rem_same"] - bbar["wake"],
             "REM-remapped − REM-same": bbar["rem_remapped"] - bbar["rem_same"]}
    diff_color = ["#6b6a63", "#1baf7a"]

    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for k, m in enumerate(DIMS):
        # top: integrated Betti per condition, one dot per seed, with geometric threshold
        a = ax[0, k]
        for j, c in enumerate(CONDITIONS):
            x = j + rng.uniform(-0.15, 0.15, n)
            a.scatter(x, bbar[c][:, k], s=10, color=SERIES[c], alpha=0.7, lw=0)
            a.hlines(np.median(bbar[c][:, k]), j - 0.3, j + 0.3, color=INK, lw=2)
        a.axhline(whisk[k], color=MUTED, ls=":", lw=1)
        a.text(2.45, whisk[k], "geometric\ntop whisker", va="bottom", ha="right", fontsize=7, color=MUTED)
        a.set_xticks(range(3), [LABEL[c] for c in CONDITIONS])
        a.set(ylabel=f"$\\bar\\beta_{m}$", ylim=(0, max(whisk[k] * 1.25, max(bbar[c][:, k].max() for c in CONDITIONS) * 1.1)))
        a.set_title(f"({'abc'[k]}) integrated $\\beta_{m}$, {n} seeds (bar = median)", loc="left", color=INK)

        # bottom: paired differences per seed
        b = ax[1, k]
        b.axhline(0, color=MUTED, lw=1)
        for j, (name, d) in enumerate(diffs.items()):
            x = j + rng.uniform(-0.15, 0.15, n)
            b.scatter(x, d[:, k], s=10, color=diff_color[j], alpha=0.7, lw=0)
            b.hlines(np.median(d[:, k]), j - 0.3, j + 0.3, color=INK, lw=2)
            p = wilcoxon(d[:, k]).pvalue
            b.text(j, b.get_ylim()[1] if False else np.max(d[:, k]), f"p = {p:.2f}", ha="center",
                   va="bottom", fontsize=8, color=INK)
        b.set_xticks(range(2), list(diffs))
        b.set(ylabel=f"difference in $\\bar\\beta_{m}$", xlim=(-0.6, 1.6))
        b.set_title(f"({'def'[k]}) paired differences (Wilcoxon p)", loc="left", color=INK)

    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    path = "data/seeds_results.npz"
    if Path(path).exists():
        bbar = load_seeds(path)
        print(f"loaded {path}")
    else:
        print(f"running {N_SEEDS} seeds ...")
        bbar = run_seeds(N_SEEDS, path)

    geo, _ = load_controls("data/controls_N60.npz")
    whisk = top_whisker(np.array([integrated_betti(c) for c in geo]))
    figure(bbar, whisk)

    n = len(bbar["wake"])
    print(f"\nfraction of seeds classified geometric in all of beta1-3 (n = {n}):")
    for c in CONDITIONS:
        print(f"  {LABEL[c]:13s} {np.mean((bbar[c] <= whisk).all(axis=1)):.2f}")
    print("\nmedian [IQR] of integrated Betti:")
    for c in CONDITIONS:
        q = np.percentile(bbar[c], [25, 50, 75], axis=0)
        print(f"  {LABEL[c]:13s} " + "   ".join(f"b{m}: {q[1, k]:.2f} [{q[0, k]:.2f}-{q[2, k]:.2f}]" for k, m in enumerate(DIMS)))
    print("\npaired differences, median and Wilcoxon p:")
    for name, (a, b) in {"REM-same - wake": ("rem_same", "wake"),
                         "REM-remapped - REM-same": ("rem_remapped", "rem_same")}.items():
        d = bbar[a] - bbar[b]
        print(f"  {name:24s} " + "   ".join(f"b{m}: {np.median(d[:, k]):+.2f} (p={wilcoxon(d[:, k]).pvalue:.2f})" for k, m in enumerate(DIMS)))

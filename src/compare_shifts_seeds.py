"""H2 across many simulated rats (seeds): does the waking map tell REM-same from REM-remapped?

For each seed: build the waking map, place both REM conditions on it, and record per condition
the median decoded shift, median true shift, median relabel-control shift and the waking-map error.
Paired across seeds: Wilcoxon signed-rank on REM-remapped vs REM-same median shifts.

Run:  uv run python src/compare_shifts_seeds.py   -> data/shift_seeds.npz, figures/checkins/11_shift_seeds.png
"""

import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from rem_shifts import analyse
from simulate import simulate_conditions
from waking_map import align_to_truth, bin_positions, build_map, population_vectors

N_SEEDS = 20
CONDS = ["rem_same", "rem_remapped"]


def run(n_seeds=N_SEEDS, path="data/shift_seeds.npz"):
    keys = [f"{c}_{m}" for c in CONDS for m in ["decoded", "true", "control", "spearman"]] + ["map_error"]
    out = {k: np.zeros(n_seeds) for k in keys}
    t = time.time()
    for s in range(n_seeds):
        sim = simulate_conditions(seed=s)
        res = analyse(sim, np.random.default_rng(1000 + s))
        for c in CONDS:
            out[f"{c}_decoded"][s] = np.median(res[c]["decoded"])
            out[f"{c}_true"][s] = np.median(res[c]["true"])
            out[f"{c}_control"][s] = np.median(res[c]["control"])
            out[f"{c}_spearman"][s] = spearmanr(res[c]["true"], res[c]["decoded"])[0]
        X = population_vectors(sim["wake"]); P = bin_positions(sim["path_wake"])
        out["map_error"][s] = np.median(align_to_truth(build_map(X)[1], P)[1])
        if (s + 1) % 5 == 0:
            print(f"  {s + 1}/{n_seeds} seeds ({time.time() - t:.0f} s)", flush=True)
    np.savez_compressed(path, **out)
    return out


def figure(r, out="figures/checkins/11_shift_seeds.png"):
    import matplotlib.pyplot as plt

    INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
    COL = {"rem_same": "#eb6834", "rem_remapped": "#1baf7a"}
    LAB = {"rem_same": "REM-same", "rem_remapped": "REM-remapped"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    n = len(r["map_error"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)

    # (a) paired median decoded shifts per seed + controls
    a = ax[0]
    same, rem = r["rem_same_decoded"] * 100, r["rem_remapped_decoded"] * 100
    for i in range(n):
        a.plot([0, 1], [same[i], rem[i]], color=GRID, lw=1, zorder=0)
    a.scatter(np.zeros(n), same, color=COL["rem_same"], s=25, zorder=2)
    a.scatter(np.ones(n), rem, color=COL["rem_remapped"], s=25, zorder=2)
    for x, c in [(0, "rem_same"), (1, "rem_remapped")]:
        a.scatter(np.full(n, x + 0.25), r[f"{c}_control"] * 100, color=MUTED, marker="x", s=20, zorder=2,
                  label="relabel control" if x == 0 else None)
    p = wilcoxon(rem, same).pvalue
    a.set_xticks([0, 1], ["REM-same", "REM-remapped"])
    a.set(xlim=(-0.4, 1.5), ylabel="median decoded shift per seed [cm]", ylim=(0, None))
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a.set_title(f"(a) {n} seeds, lines = same seed\nWilcoxon paired p = {p:.1e}", loc="left", color=INK)

    # (b) decoded vs true median shift per seed
    b = ax[1]
    for c in CONDS:
        b.scatter(r[f"{c}_true"] * 100, r[f"{c}_decoded"] * 100, color=COL[c], s=25, label=LAB[c])
    b.plot([0, 80], [0, 80], color=MUTED, ls="--", lw=1)
    b.text(78, 80, "decoded = true", ha="right", va="bottom", fontsize=8, color=MUTED)
    b.set(xlim=(0, 80), ylim=(0, 80), aspect="equal", xlabel="median true shift [cm]", ylabel="median decoded shift [cm]")
    b.legend(frameon=False, fontsize=8, loc="upper left")
    b.set_title("(b) decoded vs true, one dot per seed\n(below the line = underestimated)", loc="left", color=INK)

    # (c) waking map quality per seed
    c_ = ax[2]
    c_.hist(r["map_error"] * 100, bins=10, color="#2a78d6", edgecolor="white", linewidth=1)
    c_.set(xlabel="waking map median error [cm]", ylabel="number of seeds")
    c_.set_title(f"(c) waking map error per seed\nmedian {np.median(r['map_error'])*100:.0f} cm", loc="left", color=INK)

    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    path = "data/shift_seeds.npz"
    if Path(path).exists():
        r = dict(np.load(path)); print(f"loaded {path}")
    else:
        print(f"running {N_SEEDS} seeds ..."); r = run(N_SEEDS, path)
    figure(r)

    q = lambda v: f"{np.median(v)*100:5.1f} [{np.percentile(v,25)*100:.1f}-{np.percentile(v,75)*100:.1f}]"
    print("\nmedian over seeds [IQR], cm:")
    for c in CONDS:
        print(f"  {c:13s} decoded {q(r[c+'_decoded'])}  true {q(r[c+'_true'])}  control {q(r[c+'_control'])}"
              f"  per-cell Spearman {np.median(r[c+'_spearman']):.2f}")
    d = r["rem_remapped_decoded"] - r["rem_same_decoded"]
    print(f"\nREM-remapped > REM-same in {np.sum(d > 0)}/{len(d)} seeds; Wilcoxon p = {wilcoxon(d).pvalue:.1e}")
    print(f"REM-same < its control in {np.sum(r['rem_same_decoded'] < r['rem_same_control'])}/{len(d)} seeds")
    print(f"REM-remapped vs its control: below in {np.sum(r['rem_remapped_decoded'] < r['rem_remapped_control'])}/{len(d)} seeds")
    print(f"waking map error: median {np.median(r['map_error'])*100:.1f} cm, range {r['map_error'].min()*100:.1f}-{r['map_error'].max()*100:.1f}")

"""Synthetic place-cell data for three conditions: wake, REM-same, REM-remapped.

Model (see Checkpoint 1):
  1. The rat follows a smooth random walk in a square arena (reflecting walls).
  2. Cell i has a Gaussian place field on top of a low background rate:
     rate_i(x) = BASELINE + peak_i * exp(-|x - c_i|^2 / (2 sigma_i^2)).
  3. In each time step dt, cell i spikes with probability rate_i(x) * dt (Poisson / Bernoulli).

Run:  uv run python src/simulate.py
        -> saves data/simulation_seed0.npz and figures/checkins/01_simulation_check.png
Reload later (e.g. in a notebook started from the project folder):
        import sys; sys.path.insert(0, "src")
        from simulate import load_simulation, check_figure
        sim = load_simulation("data/simulation_seed0.npz"); check_figure(sim)
"""

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- parameters
ARENA = 1.5          # side length of the square arena [m]
DT = 0.01            # time step [s]  (10 ms)
DURATION = 15 * 60   # recording length [s]  (15 min)
N_CELLS = 60

SPEED = 0.20         # running speed [m/s]
TURN_SD = 0.10       # random change of heading per step [rad]; smaller = straighter path

SIGMA_RANGE = (0.08, 0.15)   # place-field width sigma [m], drawn per cell
PEAK_RANGE = (15.0, 25.0)    # peak firing rate [Hz], drawn per cell (raised from 10-20 so corner cells stay >= 0.2 Hz)
BASELINE = 0.1               # out-of-field (background) firing rate [Hz], same for all cells;
                             # without it ~53% of pairs had C exactly 0 (tied ranks)


# ---------------------------------------------------------------- 1. the path
def simulate_path(rng, duration=DURATION, dt=DT, speed=SPEED, turn_sd=TURN_SD, arena=ARENA):
    """Smooth random walk. Returns positions, shape (n_steps, 2), in metres.

    The heading changes a little at every step (so the rat runs rather than jitters);
    when the rat would leave the arena it bounces off the wall like a billiard ball.
    """
    n_steps = int(round(duration / dt))
    pos = np.empty((n_steps, 2))
    pos[0] = rng.uniform(0, arena, size=2)
    heading = rng.uniform(0, 2 * np.pi)
    step = speed * dt                                      # distance per step (2 mm)

    for t in range(1, n_steps):
        heading += rng.normal(0, turn_sd)
        x = pos[t - 1, 0] + step * np.cos(heading)
        y = pos[t - 1, 1] + step * np.sin(heading)
        if x < 0 or x > arena:                             # hit a left/right wall
            x = -x if x < 0 else 2 * arena - x
            heading = np.pi - heading
        if y < 0 or y > arena:                             # hit a bottom/top wall
            y = -y if y < 0 else 2 * arena - y
            heading = -heading
        pos[t] = (x, y)
    return pos


# ---------------------------------------------------------------- 2. the place fields
@dataclass
class PlaceFields:
    centres: np.ndarray  # (n_cells, 2) [m]
    sigma: np.ndarray    # (n_cells,)   [m]
    peak: np.ndarray     # (n_cells,)   [Hz]

    def rates(self, pos):
        """Firing rate of every cell at every time step, shape (n_steps, n_cells) [Hz]."""
        # squared distance between each position and each field centre
        d2 = ((pos[:, None, :] - self.centres[None, :, :]) ** 2).sum(axis=2)
        return BASELINE + self.peak * np.exp(-d2 / (2 * self.sigma ** 2))

    def shuffled(self, rng):
        """Remapping: permute the field CENTRES only.

        Cell i moves to the centre that used to belong to cell perm[i], but keeps its own
        width sigma_i and peak rate. (Permuting whole fields would make REM-remapped a mere
        relabelling of REM-same, whose Betti curves are identical by construction.)
        """
        perm = rng.permutation(len(self.centres))
        return PlaceFields(self.centres[perm], self.sigma.copy(), self.peak.copy()), perm


def make_place_fields(rng, n_cells=N_CELLS, arena=ARENA):
    return PlaceFields(
        centres=rng.uniform(0, arena, size=(n_cells, 2)),
        sigma=rng.uniform(*SIGMA_RANGE, size=n_cells),
        peak=rng.uniform(*PEAK_RANGE, size=n_cells),
    )


# ---------------------------------------------------------------- 3. the spikes
def poisson_spikes(rng, rates, dt=DT):
    """Spike (True) / no spike (False) per cell per time step: a coin flip with P = rate * dt."""
    return rng.random(rates.shape) < rates * dt


# ---------------------------------------------------------------- the three conditions
def simulate_conditions(seed=0):
    """Wake = path A; REM-same = path B, same fields; REM-remapped = path B, shuffled fields."""
    rng = np.random.default_rng(seed)
    fields = make_place_fields(rng)
    fields_remapped, perm = fields.shuffled(rng)

    path_A = simulate_path(rng)
    path_B = simulate_path(rng)

    return {
        "fields": fields,
        "fields_remapped": fields_remapped,
        "perm": perm,
        "path_wake": path_A,
        "path_rem": path_B,
        "wake": poisson_spikes(rng, fields.rates(path_A)),
        "rem_same": poisson_spikes(rng, fields.rates(path_B)),
        "rem_remapped": poisson_spikes(rng, fields_remapped.rates(path_B)),
    }


# ---------------------------------------------------------------- save / load
def save_simulation(sim, path="data/simulation_seed0.npz", seed=0):
    """Store everything (paths, fields, spikes, parameters) in one compressed file."""
    from pathlib import Path
    Path(path).parent.mkdir(exist_ok=True)
    f, fr = sim["fields"], sim["fields_remapped"]
    np.savez_compressed(
        path,
        seed=seed, dt=DT, duration=DURATION, arena=ARENA, baseline=BASELINE,
        centres=f.centres, sigma=f.sigma, peak=f.peak,
        centres_remapped=fr.centres, sigma_remapped=fr.sigma, peak_remapped=fr.peak,
        perm=sim["perm"],
        path_wake=sim["path_wake"], path_rem=sim["path_rem"],
        wake=sim["wake"], rem_same=sim["rem_same"], rem_remapped=sim["rem_remapped"],
    )


def load_simulation(path="data/simulation_seed0.npz"):
    """Inverse of save_simulation: returns the same dict that simulate_conditions returns."""
    d = np.load(path)
    sim = {k: d[k] for k in ["perm", "path_wake", "path_rem", "wake", "rem_same", "rem_remapped"]}
    sim["fields"] = PlaceFields(d["centres"], d["sigma"], d["peak"])
    sim["fields_remapped"] = PlaceFields(d["centres_remapped"], d["sigma_remapped"], d["peak_remapped"])
    return sim


# ---------------------------------------------------------------- sanity-check figure
def check_figure(sim, out="figures/checkins/01_simulation_check.png"):
    import matplotlib.pyplot as plt
    from pathlib import Path

    INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
    SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})

    fields, path, spikes = sim["fields"], sim["path_wake"], sim["wake"]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9), constrained_layout=True)

    # (a) first 2 minutes of the path
    n = int(120 / DT)
    ax[0].plot(*path[:n].T, lw=0.8, color=SERIES[0])
    ax[0].set_title("(a) wake path, first 2 min", loc="left", color=INK)

    # (b) occupancy over 15 min: does the rat cover the arena?
    h = ax[1].hist2d(*path.T, bins=30, range=[[0, ARENA], [0, ARENA]], cmap="Blues")
    fig.colorbar(h[3], ax=ax[1], label="time steps per bin")
    ax[1].set_title("(b) occupancy, 15 min", loc="left", color=INK)

    # (c) spike locations of 4 cells: do spikes cluster around the field centres?
    ax[2].plot(*path.T, lw=0.2, color=GRID, zorder=0)
    for k, cell in enumerate([0, 1, 2, 3]):
        xy = path[spikes[:, cell]]
        ax[2].scatter(*xy.T, s=3, color=SERIES[k], label=f"cell {cell}", zorder=1)
        ax[2].scatter(*fields.centres[cell], marker="+", s=120, color=INK, zorder=2)
    ax[2].legend(loc="upper left", fontsize=7, markerscale=3, frameon=True, framealpha=0.9)
    ax[2].set_title("(c) spike positions (+ = field centre)", loc="left", color=INK)

    for a in ax[:3]:
        a.set(xlim=(0, ARENA), ylim=(0, ARENA), aspect="equal", xlabel="x [m]", ylabel="y [m]")

    # (d) mean firing rates vs Giusti et al.'s 0.2-7 Hz
    mean_rate = spikes.sum(axis=0) / DURATION
    ax[3].axvspan(0.2, 7, color=GRID, alpha=0.6, lw=0, label="Giusti range 0.2–7 Hz (cut at 2)")
    ax[3].hist(mean_rate, bins=np.arange(0, 2.01, 0.1), color=SERIES[0], edgecolor="white", linewidth=1)
    ax[3].axvline(0.2, color=MUTED, lw=1, ls="--")
    ax[3].set(xlim=(0, 2), xlabel="mean firing rate [Hz]", ylabel="number of cells")
    ax[3].legend(fontsize=7, frameon=False)
    ax[3].set_title("(d) mean rate per cell (wake)", loc="left", color=INK)

    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    return mean_rate


if __name__ == "__main__":
    sim = simulate_conditions(seed=0)
    save_simulation(sim, "data/simulation_seed0.npz", seed=0)
    rates = check_figure(sim)
    print(f"steps per condition: {sim['wake'].shape[0]},  cells: {sim['wake'].shape[1]}")
    print(f"mean rate [Hz]: min {rates.min():.2f}  median {np.median(rates):.2f}  max {rates.max():.2f}")
    print(f"cells outside 0.2-7 Hz: {np.sum((rates < 0.2) | (rates > 7))}")
    for name in ["wake", "rem_same", "rem_remapped"]:
        print(f"total spikes {name:13s}: {sim[name].sum()}")

"""Clean, text-free figure panels for the slides -> figures/slides/

One PNG per panel, no titles / notes / legends; only tick numbers and very short axis labels,
large fonts. Colours are the same on every slide: wake blue, REM-same orange, REM-remapped green
(see s00_legend.png).

Run:  uv run python src/slide_figures.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).parent))
from betti import RHO, betti_curves, integrated_betti
from controls import load_controls
from correlations import correlation_matrix, field_distances
from rem_shifts import analyse
from simulate import ARENA, DT, load_simulation

OUT = Path("figures/slides")
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
COL = {"wake": "#2a78d6", "rem_same": "#eb6834", "rem_remapped": "#1baf7a"}
HIGHLIGHT = "#d03b3b"
plt.rcParams.update({"font.size": 18, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.linewidth": 1.2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.1})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def arena(ax):
    ax.add_patch(plt.Rectangle((0, 0), ARENA, ARENA, fill=False, color=MUTED, lw=1.5))
    ax.set(xlim=(-0.03, ARENA + 0.03), ylim=(-0.03, ARENA + 0.03), aspect="equal", xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)


sim = load_simulation("data/simulation_seed0.npz")
f, fr = sim["fields"], sim["fields_remapped"]
iu = np.triu_indices(60, 1)
C = {k: correlation_matrix(sim[k]) for k in COL}

# ---------------------------------------------------------------- legend
fig, ax = plt.subplots(figsize=(4, 1.6))
for i, (k, lab) in enumerate([("wake", "wake"), ("rem_same", "REM-same"), ("rem_remapped", "REM-remapped")]):
    ax.scatter(0, -i, s=200, color=COL[k]); ax.text(0.15, -i, lab, va="center", fontsize=18, color=INK)
ax.set(xlim=(-0.2, 1.6), ylim=(-2.5, 0.5)); ax.axis("off")
save(fig, "s00_legend.png")

# ---------------------------------------------------------------- slide 4: place cells in the arena
from matplotlib.colors import to_rgb

FEW = [3, 25, 8, 16]                       # well-separated cells, same as the animations where possible
FEW_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]
g = np.linspace(0, ARENA, 300)
GX, GY = np.meshgrid(g, g)


def field_layer(c, col):
    """RGBA image of one Gaussian field: colour fixed, opacity = normalised rate."""
    d2 = (GX - f.centres[c, 0]) ** 2 + (GY - f.centres[c, 1]) ** 2
    a = np.exp(-d2 / (2 * f.sigma[c] ** 2))
    img = np.zeros((*a.shape, 4)); img[..., :3] = to_rgb(col); img[..., 3] = 0.85 * a
    return img


def fields_figure(cells, cols, name, path=None, spikes=None):
    fig, ax = plt.subplots(figsize=(5, 5))
    if path is not None:
        ax.plot(*path.T, color=GRID, lw=0.6, zorder=0)
    for c, col in zip(cells, cols):
        ax.imshow(field_layer(c, col), extent=(0, ARENA, 0, ARENA), origin="lower", zorder=1)
        if spikes is not None:
            ax.scatter(*path[spikes[:, c]].T, s=7, color=col, edgecolor="white", lw=0.3, zorder=2)
    arena(ax)
    save(fig, name)


fields_figure(FEW, FEW_COL, "s04_fields_few.png")
fig, ax = plt.subplots(figsize=(5, 5))                       # all 60 fields as circles (radius = 2σ, as on slide 7)
for c in range(60):
    if c in FEW:
        col = FEW_COL[FEW.index(c)]
        ax.add_patch(Circle(f.centres[c], 2 * f.sigma[c], facecolor=col, edgecolor=col, alpha=0.75, lw=1.5, zorder=2))
    else:
        ax.add_patch(Circle(f.centres[c], 2 * f.sigma[c], facecolor=GRID, edgecolor=MUTED, alpha=0.3, lw=0.8, zorder=1))
arena(ax)
ax.set(xlim=(0, ARENA), ylim=(0, ARENA))                    # axes edge = wall, so circles are clipped
for p in ax.patches[-1:]:
    p.set_clip_on(False)                                     # keep the full wall line visible
save(fig, "s04_fields_all.png")
n2 = int(300 / DT)
fields_figure(FEW, FEW_COL, "s04_fields_path_spikes.png", sim["path_wake"][:n2], sim["wake"][:n2])

# ---------------------------------------------------------------- slide 7: three conditions
cells = [3, 25]
cell_col = ["#2a78d6", "#eb6834"]
n = int(300 / DT)
for name, path, spikes, fields in [("s07_wake.png", sim["path_wake"], sim["wake"], f),
                                    ("s07_rem_same.png", sim["path_rem"], sim["rem_same"], f),
                                    ("s07_rem_remapped.png", sim["path_rem"], sim["rem_remapped"], fr)]:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(*path[:n].T, color=GRID, lw=0.6, zorder=0)
    for col, c in zip(cell_col, cells):
        ax.add_patch(Circle(fields.centres[c], 2 * fields.sigma[c], fill=False, color=col, lw=2, ls="--"))
        ax.scatter(*path[:n][spikes[:n, c]].T, s=8, color=col, zorder=2)
    arena(ax)
    save(fig, name)

# ---------------------------------------------------------------- slide 8: C vs distance
D_wake = field_distances(f.centres)[iu]
D_remap = field_distances(fr.centres)[iu]
Cr = C["rem_remapped"][iu]
k = np.flatnonzero((iu[0] == 5) & (iu[1] == 38))[0]
for name, x in [("s08_vs_waking_map.png", D_wake), ("s08_vs_own_map.png", D_remap)]:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(x, Cr, s=8, color=COL["rem_remapped"], alpha=0.5, lw=0)
    ax.scatter(x[k], Cr[k], s=160, facecolor="none", edgecolor=HIGHLIGHT, lw=2.5, zorder=3)
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    ax.set(xlim=(0, 2), ylim=(-0.5, 19.5), xlabel="distance (m)", ylabel="C")
    save(fig, name)

# ---------------------------------------------------------------- slide 9: Betti curves (optional)
fig, ax = plt.subplots(figsize=(6, 4.5))
for kname in COL:
    ax.plot(RHO, betti_curves(C[kname])[0], lw=2.5, color=COL[kname])
ax.set(xlim=(0, 0.4), xlabel="ρ", ylabel="β₁")
save(fig, "s09_betti1_curves.png")

# ---------------------------------------------------------------- slide 10: H1
geo, shuf = load_controls("data/controls_N60.npz")
geo_b = np.array([integrated_betti(c) for c in geo])
shuf_b = np.array([integrated_betti(c) for c in shuf])
data_b = {kname: integrated_betti(betti_curves(C[kname])) for kname in COL}
for m in range(3):
    fig, ax = plt.subplots(figsize=(4.5, 5))
    bp = ax.boxplot([geo_b[:, m], shuf_b[:, m]], positions=[0, 1], widths=0.55, patch_artist=True,
                    medianprops=dict(color=INK, lw=2), flierprops=dict(markersize=3, markeredgecolor=MUTED))
    for patch in bp["boxes"]:
        patch.set(facecolor=GRID, edgecolor=MUTED)
    for j, kname in enumerate(COL):
        ax.scatter(2 + 0.18 * (j - 1), max(data_b[kname][m], 1e-3), s=110, color=COL[kname],
                   edgecolor="white", lw=1.2, zorder=3)
    ax.set_yscale("log"); ax.set_xticks([]); ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel(f"β̄{'₁₂₃'[m]}")
    save(fig, f"s10_controls_beta{m + 1}.png")

seeds = np.load("data/seeds_results.npz")
d = seeds["rem_remapped"] - seeds["rem_same"]
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.axhline(0, color=MUTED, lw=1.2)
for m in range(3):
    ax.scatter(m + rng.uniform(-0.15, 0.15, len(d)), d[:, m], s=22, color=COL["rem_remapped"], alpha=0.7, lw=0)
    ax.hlines(np.median(d[:, m]), m - 0.3, m + 0.3, color=INK, lw=3)
ax.set_xticks([0, 1, 2], ["β̄₁", "β̄₂", "β̄₃"]); ax.set(xlim=(-0.6, 2.6), ylabel="difference")
save(fig, "s10_paired_differences.png")

# slide 11 (waking map): see src/slide_waking_map.py

# ---------------------------------------------------------------- slide 12: arrows
res = analyse(sim, np.random.default_rng(0))
for cond in ["rem_same", "rem_remapped"]:
    fig, ax = plt.subplots(figsize=(5, 5))
    w, r = res["wake_dec"], res[cond]["dec_spot"]
    ax.scatter(*w.T, s=26, color=MUTED, zorder=2)
    for i in range(len(w)):
        ax.annotate("", r[i], w[i], arrowprops=dict(arrowstyle="->", color=COL[cond], lw=1.4))
    arena(ax)
    save(fig, f"s12_arrows_{cond}.png")

# ---------------------------------------------------------------- slide 13: H2 paired shifts
sh = np.load("data/shift_seeds.npz")
same, rem = sh["rem_same_decoded"] * 100, sh["rem_remapped_decoded"] * 100
fig, ax = plt.subplots(figsize=(5, 5))
for i in range(len(same)):
    ax.plot([0, 1], [same[i], rem[i]], color=GRID, lw=1.5, zorder=0)
ax.scatter(np.zeros_like(same), same, s=60, color=COL["rem_same"], zorder=2)
ax.scatter(np.ones_like(rem), rem, s=60, color=COL["rem_remapped"], zorder=2)
ax.set_xticks([]); ax.set(xlim=(-0.4, 1.4), ylim=(0, 45), ylabel="shift (cm)")
save(fig, "s13_paired_shifts.png")

print(sorted(p.name for p in OUT.glob("*.png")))

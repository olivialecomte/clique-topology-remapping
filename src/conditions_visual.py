"""Visual: what is the same and what differs between wake, REM-same and REM-remapped.

Same three cells followed through all conditions (seed 0, first 5 min of each path).
Run:  uv run python src/conditions_visual.py   -> figures/checkins/10_conditions_explained.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).parent))
from simulate import ARENA, DT, load_simulation

INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})

sim = load_simulation("data/simulation_seed0.npz")
f, fr = sim["fields"], sim["fields_remapped"]


def inside(c, m=0.3):
    return np.all((c > m) & (c < ARENA - m), axis=1)


# pick 3 cells with interior, well-separated fields in both wake and remapped layouts
ok = np.flatnonzero(inside(f.centres) & inside(fr.centres))
cells = [ok[0]]
for i in ok[1:]:
    if all(np.linalg.norm(f.centres[i] - f.centres[j]) > 0.5 and
           np.linalg.norm(fr.centres[i] - fr.centres[j]) > 0.5 for j in cells):
        cells.append(i)
    if len(cells) == 3:
        break

n = int(300 / DT)                                    # first 5 minutes
panels = [
    ("(a) WAKE", "path A (the real run)", sim["path_wake"], sim["wake"], f,
     "fields at their waking spots"),
    ("(b) REM-same", "path B (a different 'imagined' run)", sim["path_rem"], sim["rem_same"], f,
     "SAME fields as wake → spikes land in the same places"),
    ("(c) REM-remapped", "path B again (same as REM-same)", sim["path_rem"], sim["rem_remapped"], fr,
     "field centres moved → the same cells fire elsewhere"),
]

fig, ax = plt.subplots(1, 3, figsize=(15, 6.3), constrained_layout=True)
for a, (title, pathlab, path, spikes, fields, note) in zip(ax, panels):
    a.plot(*path[:n].T, color=GRID, lw=0.6, zorder=0)
    for col, c in zip(COLORS, cells):
        a.add_patch(Circle(fields.centres[c], 2 * fields.sigma[c], fill=False, color=col, lw=1.5, ls="--"))
        xy = path[:n][spikes[:n, c]]
        a.scatter(*xy.T, s=6, color=col, zorder=2, label=f"cell {c}")
    a.add_patch(plt.Rectangle((0, 0), ARENA, ARENA, fill=False, color=MUTED))
    [sp.set_visible(False) for sp in a.spines.values()]
    a.set(xlim=(-0.05, ARENA + 0.05), ylim=(-0.05, ARENA + 0.05), aspect="equal", xticks=[], yticks=[])
    a.set_title(f"{title}\n{pathlab}", loc="left", color=INK)
    a.text(0, -0.03, "→ " + note, transform=a.transAxes, va="top", fontsize=9, color=INK)
ax[0].legend(frameon=True, framealpha=0.9, fontsize=8, loc="upper right", markerscale=2)

fig.supxlabel("Grey line = path (first 5 min).  Dots = where the rat was when the cell spiked.  "
             "Dashed circle = the cell's field.", color=INK, fontsize=10)
fig.savefig("figures/checkins/10_conditions_explained.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
print("cells:", cells)

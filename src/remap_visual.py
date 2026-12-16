"""Toy visual: 'shuffle field centres only' (used) vs 'shuffle whole fields' (not used).

Four cells whose fields differ in size (width sigma) and strength (peak rate).
Remapping moves each cell to another cell's spot: A -> B's spot, B -> C's, C -> D's, D -> A's.

Run:  uv run python src/remap_visual.py   -> figures/checkins/06_remapping_explained.png
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

INK, MUTED = "#1a1a19", "#6b6a63"

# name: (spot during wake, width sigma [m], peak [Hz], colour)
cells = {
    "A": ((0.40, 1.10), 0.09, 15, "#2a78d6"),   # small, weak
    "B": ((1.10, 1.10), 0.15, 25, "#eb6834"),   # big, strong
    "C": ((1.10, 0.40), 0.11, 18, "#1baf7a"),
    "D": ((0.40, 0.40), 0.13, 22, "#eda100"),
}
moves_to = {"A": "B", "B": "C", "C": "D", "D": "A"}   # A goes to B's spot, ...

spot = {k: v[0] for k, v in cells.items()}
versions = {
    "(a) Wake / REM-same": {k: (spot[k], s, p) for k, (_, s, p, _) in cells.items()},
    "(b) Whole fields swapped (NOT used)": {
        k: (spot[moves_to[k]], cells[moves_to[k]][1], cells[moves_to[k]][2]) for k in cells},
    "(c) REM-remapped: centres only (USED)": {
        k: (spot[moves_to[k]], cells[k][1], cells[k][2]) for k in cells},
}
subtitles = [
    "each cell has its own spot, size and strength",
    "cell takes another cell's spot, size AND strength\n→ the picture looks identical to (a), only the names changed",
    "cell takes another cell's spot but keeps its OWN size and strength\n→ a genuinely different map",
]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(1, 3, figsize=(15, 6.2), constrained_layout=True)
for a, (title, fields), sub in zip(ax, versions.items(), subtitles):
    a.add_patch(Rectangle((0, 0), 1.5, 1.5, fill=False, color=MUTED, lw=1))
    for k, (centre, sigma, peak) in fields.items():
        colour = cells[k][3]
        alpha = 0.15 + 0.6 * (peak - 15) / 10                       # stronger fill = higher peak
        a.add_patch(Circle(centre, 2 * sigma, color=colour, alpha=alpha, lw=0))
        a.add_patch(Circle(centre, 2 * sigma, fill=False, color=colour, lw=2))
        a.text(*centre, f"cell {k}\nσ = {sigma*100:.0f} cm\n{peak} Hz", ha="center", va="center",
               fontsize=9, color=INK, fontweight="bold")
    a.set(xlim=(-0.05, 1.55), ylim=(-0.05, 1.55), aspect="equal", xticks=[], yticks=[])
    a.set_title(f"{title}\n{sub}", loc="left", color=INK, fontsize=9.5)

for a in ax:
    for side in a.spines.values():
        side.set_visible(False)
fig.supxlabel("Circle size = field width σ; stronger colour = higher peak rate.   "
             "Remapping: A → B's spot, B → C's spot, C → D's spot, D → A's spot.",
             color=INK, fontsize=10.5)
fig.savefig("figures/checkins/06_remapping_explained.png", dpi=150, bbox_inches="tight", pad_inches=0.2)

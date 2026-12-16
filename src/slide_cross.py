"""Slide 5 build-up: five cells in a cross, in wake / REM-same / REM-remapped -> figures/slides/s05_*.png

Three images with identical layout, for three clicks in Google Slides:
  s05_1_names.png          cells named: REM-remapped has a different cell in the middle
  s05_2_no_names.png       names removed: all three are the same shape (all clique topology sees)
  s05_3_new_neighbours.png names back: REM-remapped's pairs never seen awake drawn dashed in red

Run:  uv run python src/slide_cross.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path("figures/slides")
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#d9d8d2"
COL = {"wake": "#2a78d6", "rem_same": "#eb6834", "rem_remapped": "#1baf7a"}
HIGHLIGHT = "#d03b3b"

SLOTS = {"centre": (0, 0), "up": (0, 1.6), "left": (-1.6, 0), "right": (1.6, 0), "down": (0, -1.6)}
LAYOUT = {                                         # which cell sits in which slot
    "wake":         {"centre": "C", "up": "A", "left": "B", "right": "D", "down": "E"},
    "rem_same":     {"centre": "C", "up": "A", "left": "B", "right": "D", "down": "E"},
    "rem_remapped": {"centre": "A", "up": "E", "left": "C", "right": "B", "down": "D"},
}
ARMS = ["up", "left", "right", "down"]


def pairs(layout):
    return {frozenset((layout["centre"], layout[a])) for a in ARMS}


WAKE_PAIRS = pairs(LAYOUT["wake"])


def draw(step, name):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, cond in zip(axes, COL):
        lay = LAYOUT[cond]
        named = step != 2
        col = COL[cond] if named else MUTED
        for a in ARMS:
            new = frozenset((lay["centre"], lay[a])) not in WAKE_PAIRS
            (x0, y0), (x1, y1) = SLOTS["centre"], SLOTS[a]
            if step == 3 and new:
                ax.plot([x0, x1], [y0, y1], color=HIGHLIGHT, lw=5, ls=(0, (1.6, 1.1)), zorder=1,
                        solid_capstyle="round")
            else:
                ax.plot([x0, x1], [y0, y1], color=col if named else GRID, lw=5, zorder=1,
                        solid_capstyle="round")
        for slot, (x, y) in SLOTS.items():
            if named:
                ax.scatter(x, y, s=2600, facecolor="white", edgecolor=col, lw=4, zorder=2)
                ax.text(x, y, lay[slot], ha="center", va="center", fontsize=30, fontweight="bold",
                        color=INK, zorder=3)
            else:
                ax.scatter(x, y, s=2600, facecolor=GRID, edgecolor=MUTED, lw=4, zorder=2)
        ax.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), aspect="equal")
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.08)
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)


draw(1, "s05_1_names.png")
draw(2, "s05_2_no_names.png")
draw(3, "s05_3_new_neighbours.png")
print(sorted(p.name for p in OUT.glob("s05_*.png")))

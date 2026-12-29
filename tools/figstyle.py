"""Shared Matplotlib settings so that every course figure looks the same.

Import this module before plotting:

    from figstyle import COLORS, save
"""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

# One palette for every figure. "normal" and "attack" keep the same colors throughout the course.
COLORS = {
    "normal": "#3B6E9E",
    "attack": "#C0492C",
    "accent": "#1B3A5C",
    "gray": "#8A929C",
    "light": "#D4D8DE",
    "green": "#2E7D4F",
    "gold": "#C9A64B",
    "purple": "#6B4C9A",
}
CYCLE = [COLORS["normal"], COLORS["attack"], COLORS["green"], COLORS["gold"], COLORS["purple"], COLORS["gray"]]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
    "axes.grid": True,
    "grid.color": "#E6E8EB",
    "grid.linewidth": 0.6,
    "figure.dpi": 100,
    "savefig.bbox": "tight",
    "savefig.dpi": 220,
    "savefig.pad_inches": 0.05,
    "svg.fonttype": "path",
    "svg.hashsalt": "course",
})

WIDTH = 6.8  # inches; figures are displayed at the width of the text column


def save(fig, name):
    """Write figures/<name>.svg with fixed metadata, so rebuilding gives identical files."""
    FIGURES.mkdir(exist_ok=True)
    svg = io.StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None, "Creator": "Matplotlib"})
    (FIGURES / f"{name}.svg").write_text(svg.getvalue(), encoding="utf-8", newline="\n")
    plt.close(fig)
    print("wrote", f"figures/{name}.svg")

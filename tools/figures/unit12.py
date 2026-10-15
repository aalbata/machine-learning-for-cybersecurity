"""Figures for Unit 12."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from figstyle import COLORS, WIDTH, save


def box(ax, x, y, w, h, text, ec, fontsize=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=ec, lw=1.2, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, zorder=3)


def arrow(ax, x0, y0, x1, y1, color=None, ls="-", rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color or COLORS["gray"], lw=1.1, ls=ls,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2), zorder=1)


def project_workflow():
    """Lesson 12.1: stages of a capstone project and their artifacts, in two rows."""
    stages = [("1  Problem and\nthreat model", "decision, adversary,\nalert budget"),
              ("2  Data", "datasheet, license,\nauthorization"),
              ("3  Evaluation\nprotocol", "split, leakage checks,\nbaselines, seeds"),
              ("4  Experiments", "results with intervals,\nablations"),
              ("5  Error analysis\nand robustness", "per-family results,\nevasion, drift"),
              ("6  Report and\npackage", "report, code, pinned\nversions, README")]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
    w, h = 2.9, 0.75
    pos = [(0.15, 3.6), (3.55, 3.6), (6.95, 3.6), (6.95, 1.2), (3.55, 1.2), (0.15, 1.2)]
    for (name, art), (x, y) in zip(stages, pos):
        box(ax, x, y, w, h, name, COLORS["accent"])
        ax.text(x + w / 2, y - 0.12, art, ha="center", va="top", fontsize=7.4, color=COLORS["accent"])
    arrow(ax, 3.05, 3.97, 3.55, 3.97)
    arrow(ax, 6.45, 3.97, 6.95, 3.97)
    arrow(ax, 9.7, 3.6, 9.7, 1.95)
    arrow(ax, 6.95, 1.57, 6.45, 1.57)
    arrow(ax, 3.55, 1.57, 3.05, 1.57)
    # A failed check in the error analysis sends the project back to the data and the protocol.
    arrow(ax, 5.0, 1.95, 5.0, 3.05, color=COLORS["attack"], ls="--")
    ax.text(5.1, 2.5, "a failed check sends the\nproject back to data\nand protocol", ha="left", va="center",
            fontsize=7.4, color=COLORS["attack"])
    save(fig, "u12-project-workflow")


if __name__ == "__main__":
    project_workflow()

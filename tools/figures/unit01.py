"""Figures for Unit 1."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from figstyle import COLORS, WIDTH, save

LAB01 = Path(__file__).resolve().parents[2] / "labs" / "results" / "lab01-first-look.json"


def frequency_tree():
    """The worked example of Lesson 1.2 as a tree of natural frequencies."""
    n, base, tpr, fpr = 100_000, 0.001, 0.99, 0.01
    attacks = round(n * base)
    normal = n - attacks
    tp = round(attacks * tpr)
    fn = attacks - tp
    fp = round(normal * fpr)
    tn = normal - fp

    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, text, color, w=2.2):
        ax.text(x, y, text, ha="center", va="center", fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=color, lw=1.3), zorder=3)

    def edge(x0, y0, x1, y1, label):
        ax.plot([x0, x1], [y0, y1], color=COLORS["gray"], lw=1, zorder=1)
        side = "right" if x1 < x0 else "left"
        dx = -0.12 if x1 < x0 else 0.12
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, label, ha=side, va="center", fontsize=8.5, color=COLORS["accent"])

    box(5, 5.3, f"{n:,} connections", COLORS["accent"])
    box(2.5, 3.2, f"{attacks:,} attacks", COLORS["attack"])
    box(7.5, 3.2, f"{normal:,} normal", COLORS["normal"])
    edge(5, 5.0, 2.5, 3.5, "0.1%")
    edge(5, 5.0, 7.5, 3.5, "99.9%")
    box(1.3, 0.9, f"{tp:,} alerts\n(true positives)", COLORS["attack"])
    box(3.7, 0.9, f"{fn:,} missed\n(false negative)", COLORS["gray"])
    box(6.3, 0.9, f"{fp:,} alerts\n(false positives)", COLORS["normal"])
    box(8.7, 0.9, f"{tn:,} quiet\n(true negatives)", COLORS["gray"])
    edge(2.5, 2.9, 1.3, 1.35, "detected 99%")
    edge(2.5, 2.9, 3.7, 1.35, "1%")
    edge(7.5, 2.9, 6.3, 1.35, "false alarm 1%")
    edge(7.5, 2.9, 8.7, 1.35, "99%")
    save(fig, "u01-frequency-tree")


def precision_vs_base_rate():
    """Precision as a function of the base rate, from Bayes' rule as written in Lesson 1.2."""
    pi = np.logspace(-6, -0.3, 400)
    tpr = 0.99
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    styles = [(1e-2, "-", "0.01"), (1e-3, "--", "0.001"), (1e-4, "-.", "0.0001"), (1e-5, ":", "0.00001")]
    for fpr, ls, txt in styles:
        prec = tpr * pi / (tpr * pi + fpr * (1 - pi))
        ax.plot(pi, prec, ls, color=COLORS["accent"], label=f"false positive rate {txt}")
    ax.set_xscale("log")
    ax.set_xlabel("Base rate (share of connections that are attacks)")
    ax.set_ylabel("Precision (share of alerts that are real)")
    ax.set_ylim(0, 1.02)
    # The worked example: base rate 0.1%, TPR 0.99, FPR 0.01.
    p_ex = tpr * 1e-3 / (tpr * 1e-3 + 1e-2 * (1 - 1e-3))
    ax.plot([1e-3], [p_ex], "o", color=COLORS["attack"], zorder=4)
    ax.annotate(f"worked example\nprecision {p_ex:.1%}", (1e-3, p_ex), xytext=(2.2e-3, 0.30),
                fontsize=8.5, arrowprops=dict(arrowstyle="-", color=COLORS["gray"], lw=0.8))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, title="Detector with true positive rate 0.99 and", title_fontsize=9)
    save(fig, "u01-precision-vs-base-rate")


def _box(ax, x, y, w, h, text, ec, fc="white", fontsize=8.5, lw=1.2):
    """A rounded box centered at (x, y) with a text label."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, zorder=3)


def _arrow(ax, x0, y0, x1, y1, color=None, lw=1.1, ls="-", rad=0.0):
    """An arrow from (x0, y0) to (x1, y1), optionally curved."""
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10,
                                 color=color or COLORS["gray"], lw=lw, ls=ls, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))


def ml_pipeline():
    """Lesson 1.1: where learned components sit in a detection pipeline, and where attacks on them enter."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.8))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    top, low, h = 4.0, 1.9, 1.15
    stages = [(1.15, 2.15, "Events\n(flows, logs,\nmail, files)"), (3.45, 1.8, "Feature\nextraction"),
              (5.75, 1.8, "Learned\nmodel"), (8.05, 1.8, "Scores and\nalerts"), (10.35, 1.8, "Analyst\ntriage"),
              (12.38, 1.62, "Response")]
    for x, w, label in stages:
        model = label.startswith("Learned")
        _box(ax, x, top, w, h, label, COLORS["accent"] if model else COLORS["normal"],
             fc="#EEF3F8" if model else "white")
    for (x0, w0, _), (x1, w1, _) in zip(stages[:-1], stages[1:]):
        _arrow(ax, x0 + w0 / 2, top, x1 - w1 / 2, top)
    # The training path below the main line.
    _box(ax, 1.15, low, 2.15, 1.0, "Training data\nand labels", COLORS["normal"])
    _box(ax, 3.45, low, 1.8, 1.0, "Training", COLORS["normal"])
    _arrow(ax, 2.22, low, 2.55, low)
    _arrow(ax, 4.35, low + 0.25, 5.2, top - h / 2)
    # Analyst verdicts become labels for retraining: down, left, then up into the training data.
    fb = 0.75
    ax.plot([10.35, 10.35, 1.7], [top - h / 2, fb, fb], ls="--", color=COLORS["gray"], lw=1.1, zorder=1)
    _arrow(ax, 1.7, fb, 1.7, low - 0.5, ls="--")
    ax.text(7.0, fb - 0.32, "analyst verdicts become labels for retraining", fontsize=8, color=COLORS["gray"],
            ha="center", va="center")

    def attack(x, y, label, tx, ty, ha="center"):
        ax.plot([x, tx], [y, ty + (-0.32 if ty > y else 0.32)], color=COLORS["attack"], lw=0.8, zorder=4)
        ax.plot([x], [y], "o", ms=7, color=COLORS["attack"], zorder=5)
        ax.text(tx, ty, label, fontsize=8, color=COLORS["attack"], ha=ha, va="center")

    attack(1.15, top + h / 2, "evasion: inputs crafted\nto avoid detection", 1.4, 5.95)
    attack(5.75, top + h / 2, "misuse: steering a generative\nmodel to harmful output", 5.4, 5.95)
    attack(8.05, top + h / 2, "privacy: queries that extract\nthe model or its training data", 9.9, 5.95)
    attack(0.6, low - 0.5, "poisoning:\ntampered data\nor labels", 0.75, 0.22, ha="left")
    save(fig, "u01-ml-pipeline")


def signature_vs_learned():
    """Lesson 1.1: an illustration of the complementary failure modes of signatures and learned detectors."""
    rng = np.random.default_rng(7)
    normal = rng.normal([0.0, 0.0], [1.0, 0.8], size=(260, 2))
    known = rng.normal([3.0, 2.2], [0.18, 0.18], size=(18, 2))
    variants = rng.normal([3.3, 1.2], [0.35, 0.3], size=(14, 2))
    novel = rng.normal([-2.6, 2.4], [0.25, 0.25], size=(10, 2))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ax.scatter(normal[:, 0], normal[:, 1], s=9, color=COLORS["normal"], alpha=0.55, lw=0, label="normal")
    ax.scatter(known[:, 0], known[:, 1], s=22, marker="o", color=COLORS["attack"], lw=0, label="known attack")
    ax.scatter(variants[:, 0], variants[:, 1], s=26, marker="^", color=COLORS["attack"], lw=0,
               label="variant of a\nknown attack")
    ax.scatter(novel[:, 0], novel[:, 1], s=30, marker="s", color=COLORS["attack"], lw=0, label="novel attack")
    # A signature matches the exact known pattern only.
    ax.add_patch(Rectangle((2.55, 1.75), 0.9, 0.9, fill=False, ec=COLORS["accent"], lw=1.4))
    ax.text(3.55, 2.2, "signature", fontsize=8.5, color=COLORS["accent"], ha="left", va="center")
    # A learned boundary separates the region of known attacks from the normal cloud.
    xs = np.linspace(-0.6, 4.6, 50)
    ax.plot(xs, 2.9 - 1.05 * xs, "--", color=COLORS["gray"], lw=1.3)
    ax.text(0.35, 3.0, "learned boundary\n(alerts to its upper right)", fontsize=8.5, color=COLORS["gray"],
            ha="left", va="center")
    ax.set_xlim(-4.2, 5.6)
    ax.set_ylim(-2.6, 3.6)
    ax.set_xlabel("Feature 1 (arbitrary units)")
    ax.set_ylabel("Feature 2 (arbitrary units)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5, handletextpad=0.3)
    save(fig, "u01-signature-vs-learned")


def workflow():
    """Lesson 1.3: the end-to-end workflow as a loop."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    y1, y2, h = 3.9, 1.3, 1.15
    row1 = [(1.1, 1.85, "Frame the\ndecision\nand its costs"), (3.4, 1.75, "Collect\nand label\ndata"),
            (5.7, 1.75, "Build\nfeatures"), (8.0, 1.85, "Split as in\ndeployment"), (10.95, 1.75, "Train")]
    row2 = [(10.95, 2.5, "Evaluate at an\noperating point"), (7.6, 1.75, "Deploy"), (4.6, 1.75, "Monitor\nfor drift"),
            (1.6, 1.75, "Retrain\n(with care)")]
    for x, w, s in row1:
        _box(ax, x, y1, w, h, s, COLORS["normal"])
    for x, w, s in row2:
        _box(ax, x, y2, w, h, s, COLORS["attack"] if s.startswith("Retrain") else COLORS["accent"])
    for (x0, w0, _), (x1, w1, _) in zip(row1[:-1], row1[1:]):
        _arrow(ax, x0 + w0 / 2, y1, x1 - w1 / 2, y1)
    _arrow(ax, 10.95, y1 - h / 2, 10.95, y2 + h / 2)
    for (x0, w0, _), (x1, w1, _) in zip(row2[:-1], row2[1:]):
        _arrow(ax, x0 - w0 / 2, y2, x1 + w1 / 2, y2)
    _arrow(ax, 1.6, y2 + h / 2, 3.1, y1 - h / 2, ls="--")
    ax.text(2.75, 2.6, "new labels", fontsize=8, color=COLORS["gray"], ha="left")
    _arrow(ax, 9.7, y2 + h / 2 - 0.1, 3.8, y1 - h / 2, ls=":", rad=0.1)
    ax.text(5.3, 2.25, "if evaluation fails, reframe or fix the data", fontsize=8, color=COLORS["gray"],
            ha="center", va="center")
    save(fig, "u01-workflow")


def attacks_per_day():
    """Lesson 1.3: attack records per day and family, from Lab 1."""
    data = json.loads(LAB01.read_text(encoding="utf-8"))["data"]
    days = np.array(data["days"])
    order = ["scan", "bruteforce", "dos", "exfil", "c2beacon"]
    colors = [COLORS["attack"], COLORS["gold"], COLORS["green"], COLORS["purple"], COLORS["accent"]]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    bottom = np.zeros(len(days))
    for fam, col in zip(order, colors):
        v = np.array(data["per_day"][fam])
        ax.bar(days, v, bottom=bottom, width=0.8, color=col, edgecolor="white", linewidth=0.8, label=fam, zorder=2)
        bottom += v
    ax.axvline(9.5, color=COLORS["gray"], lw=1, ls="--", zorder=1)
    ax.text(9.6, bottom.max() * 1.02, "test days in Lab 1", fontsize=8.5, color=COLORS["gray"], va="bottom")
    ax.set_xticks(days)
    ax.set_xlabel("Day of the capture (day 0 is 3 March 2025)")
    ax.set_ylabel("Attack records per day")
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=5, handlelength=1.2, columnspacing=1.2)
    save(fig, "u01-attacks-per-day")


def feature_overlap():
    """Lesson 1.3: distributions of two features for normal and attack records, from Lab 1."""
    data = json.loads(LAB01.read_text(encoding="utf-8"))["data"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    panels = [("log_src_bytes", "(a) Bytes sent by the source", "log10(src_bytes + 1)"),
              ("count", "(b) Connections to the same host", "count (connections)")]
    for ax, (key, title, xlabel) in zip(axes, panels):
        d = data[key]
        edges = np.array(d["edges"])
        widths = np.diff(edges)
        for cls, col in [("normal", COLORS["normal"]), ("attack", COLORS["attack"])]:
            c = np.array(d[cls], dtype=float)
            ax.stairs(c / (c.sum() * widths), edges, color=col, lw=1.5, label=cls)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density within class")
    axes[1].set_xlim(0, 180)
    axes[1].legend(loc="upper right")
    fig.tight_layout(w_pad=2.0)
    save(fig, "u01-feature-overlap")


if __name__ == "__main__":
    frequency_tree()
    precision_vs_base_rate()
    ml_pipeline()
    signature_vs_learned()
    workflow()
    attacks_per_day()
    feature_overlap()

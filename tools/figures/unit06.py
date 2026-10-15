"""Figures for Unit 6."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from figstyle import COLORS, WIDTH, save

RESULTS = Path(__file__).resolve().parent.parent.parent / "labs" / "results"


def load(lab):
    return json.loads((RESULTS / f"{lab}.json").read_text())["data"]


# ------------------------------------------------------------------ Lesson 6.1

def convolution_diagram():
    """A 3x3 filter sliding over an input, producing one output, with max pooling."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})

    ax = axes[0]
    ax.set_title("(a) convolution: one shared filter at two positions", fontsize=9)
    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(-0.5, 6.0)
    ax.axis("off")
    # input grid 5x5
    for i in range(5):
        for j in range(5):
            ax.add_patch(Rectangle((j, 5 - i - 1), 1, 1, fc=COLORS["light"], ec="white", lw=1))
    # two 3x3 receptive fields
    ax.add_patch(Rectangle((0, 2), 3, 3, fc="none", ec=COLORS["normal"], lw=2))
    ax.add_patch(Rectangle((2, 0), 3, 3, fc="none", ec=COLORS["attack"], lw=2))
    # output grid 3x3, to the right
    ox = 6.2
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((ox + j, 3 - i), 1, 1, fc=COLORS["light"], ec="white", lw=1))
    ax.add_patch(Rectangle((ox, 3), 1, 1, fc="none", ec=COLORS["normal"], lw=2))
    ax.add_patch(Rectangle((ox + 2, 1), 1, 1, fc="none", ec=COLORS["attack"], lw=2))
    ax.annotate("", xy=(ox - 0.2, 3.5), xytext=(3.1, 3.5),
                arrowprops=dict(arrowstyle="->", color=COLORS["normal"], lw=1.3))
    ax.annotate("", xy=(ox + 2.5, 1.0), xytext=(5.1, 1.5),
                arrowprops=dict(arrowstyle="->", color=COLORS["attack"], lw=1.3))
    ax.text(2.5, 5.4, "input (5 by 5)", ha="center", fontsize=8.5)
    ax.text(ox + 1.5, 4.4, "feature map (3 by 3)", ha="center", fontsize=8.5)
    ax.text(1.5, -0.4, "same 3 by 3 weights at every position", ha="center", fontsize=8, color=COLORS["accent"])

    ax = axes[1]
    ax.set_title("(b) 2 by 2 max pooling", fontsize=9)
    ax.set_xlim(-0.3, 7.4)
    ax.set_ylim(-1.0, 4.3)
    ax.axis("off")
    vals = np.array([[1, 3, 2, 0], [4, 2, 1, 1], [0, 1, 5, 2], [2, 0, 3, 4]])
    for i in range(4):
        for j in range(4):
            ax.add_patch(Rectangle((j, 3 - i), 1, 1, fc=COLORS["light"], ec="white"))
            ax.text(j + 0.5, 3 - i + 0.5, str(vals[i, j]), ha="center", va="center", fontsize=8)
    for y0 in (2, 0):
        for x0 in (0, 2):
            ax.add_patch(Rectangle((x0, y0), 2, 2, fc="none", ec=COLORS["accent"], lw=1.5))
    pooled = np.array([[4, 2], [2, 5]])
    for i in range(2):
        for j in range(2):
            ax.add_patch(Rectangle((5.3 + j, 1.5 - i), 1, 1, fc="#DCE6F0", ec=COLORS["accent"]))
            ax.text(5.3 + j + 0.5, 1.5 - i + 0.5, str(pooled[i, j]), ha="center", va="center", fontsize=8.5)
    ax.annotate("", xy=(5.2, 1.5), xytext=(4.2, 1.5), arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.2))
    ax.text(3.5, -0.7, "keeps the largest value in each window", ha="center", fontsize=8, color=COLORS["accent"])
    save(fig, "u06-convolution")


def cnn_params():
    """Parameter count per layer of the lab CNN; the fully connected layers dominate."""
    d = load("lab06-cnn")
    names, counts = d["layer_names"], d["layer_counts"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    colors = [COLORS["normal"] if n.startswith("conv") else COLORS["attack"] for n in names]
    bars = ax.bar(names, counts, color=colors, width=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Trainable parameters (log scale)")
    ax.set_xlabel("Layer")
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c * 1.3, f"{c:,}", ha="center", fontsize=8)
    ax.set_ylim(top=max(counts) * 4)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["normal"]),
               plt.Rectangle((0, 0), 1, 1, color=COLORS["attack"])]
    ax.legend(handles, ["convolutional (shared weights)", "fully connected"], loc="upper left")
    save(fig, "u06-cnn-params")


def cnn_filters():
    """First-layer filters and the feature map each filter produces on an example digit."""
    d = load("lab06-cnn")
    filters = np.array(d["filters"])
    fmaps = np.array(d["feature_maps"])
    img = np.array(d["example_img"])
    fig = plt.figure(figsize=(WIDTH, 3.0))
    gs = fig.add_gridspec(2, 9, height_ratios=[1, 1])
    ax0 = fig.add_subplot(gs[:, 0])
    ax0.imshow(img, cmap="gray_r")
    ax0.set_title("input", fontsize=8)
    ax0.axis("off")
    for k in range(8):
        ax = fig.add_subplot(gs[0, k + 1])
        ax.imshow(filters[k], cmap="gray")
        ax.axis("off")
        if k == 0:
            ax.set_ylabel("")
    for k in range(8):
        ax = fig.add_subplot(gs[1, k + 1])
        ax.imshow(fmaps[k], cmap="gray_r")
        ax.axis("off")
    fig.text(0.56, 0.955, "eight learned 3 by 3 filters", ha="center", fontsize=8.5)
    fig.text(0.56, 0.48, "their feature maps on the input", ha="center", fontsize=8.5)
    save(fig, "u06-cnn-filters")


def transfer_curve():
    """Accuracy versus number of labeled images: frozen features vs training from scratch."""
    d = load("lab06-cnn")
    sizes = d["sizes"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.errorbar(sizes, d["transfer_mean"], yerr=d["transfer_std"], marker="o",
                color=COLORS["normal"], capsize=3, label="frozen ResNet-18 features + logistic regression")
    ax.errorbar(sizes, d["scratch_mean"], yerr=d["scratch_std"], marker="s",
                color=COLORS["attack"], capsize=3, label="small CNN trained from scratch")
    ax.axhline(0.1, ls=":", color=COLORS["gray"], lw=1)
    ax.text(sizes[0], 0.12, "chance (10 classes)", fontsize=8, color=COLORS["gray"])
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Labeled training images (balanced over 10 classes)")
    ax.set_ylabel("CIFAR-10 test accuracy")
    ax.set_ylim(0, 0.8)
    ax.legend(loc="upper left")
    save(fig, "u06-transfer-curve")


# ------------------------------------------------------------------ Lesson 6.2

def log_window():
    """A sliding window of w events feeding a next-event prediction with a top-g decision."""
    seq = ["LOGIN", "AUTH_OK", "LIST_DIR", "READ_FILE", "WRITE_FILE", "LOGOUT"]
    W = 1.45
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    ax.set_xlim(-0.3, len(seq) * W + 5.0)
    ax.set_ylim(-1.6, 1.6)
    ax.axis("off")
    for i, e in enumerate(seq):
        inside = 2 <= i <= 4
        fc = "#DCE6F0" if inside else COLORS["light"]
        ax.add_patch(Rectangle((i * W, 0), W - 0.12, 0.8, fc=fc, ec=COLORS["gray"]))
        ax.text(i * W + (W - 0.12) / 2, 0.4, e, ha="center", va="center", fontsize=6.3)
    ax.add_patch(Rectangle((2 * W - 0.06, -0.1), 3 * W, 1.0, fc="none", ec=COLORS["accent"], lw=2))
    ax.text(2 * W + 1.5 * W - 0.06, 1.15, "window of w = 3 events", ha="center", fontsize=8.5, color=COLORS["accent"])
    px = len(seq) * W + 0.2
    ax.annotate("", xy=(px - 0.1, 0.62), xytext=(5 * W - 0.2, 0.9),
                arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.3,
                                connectionstyle="arc3,rad=-0.35"))
    ax.text(5 * W + (W - 0.12) / 2, -0.15, "actual\nnext event", ha="center", va="top", fontsize=7,
            color=COLORS["gray"])
    ax.text(px, 1.15, "model's ranked prediction", fontsize=8)
    # Next-event probabilities after WRITE_FILE in the Lab 6b workflow.
    preds = [("LOGOUT", 0.50), ("READ_FILE", 0.30), ("WRITE_FILE", 0.20), ("LIST_DIR", 0.00)]
    for k, (name, p) in enumerate(preds):
        y = 0.65 - k * 0.42
        c = COLORS["green"] if k < 2 else COLORS["attack"]
        ax.add_patch(Rectangle((px, y - 0.12), 0.24, 0.24, fc=c, ec="none"))
        ax.text(px + 0.35, y, f"{name}  ({p:.2f})", va="center", fontsize=7.2, color=COLORS["accent"])
    ax.text(0.0, -1.3, "top g = 2 (green) count as normal; an event outside the top g flags the sequence",
            fontsize=7.5, color=COLORS["accent"])
    save(fig, "u06-log-window")


def lstm_cell():
    """Schematic of an LSTM cell: three gates computed from the input, acting on the cell state."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.add_patch(Rectangle((1.2, 0.5), 7.6, 3.9, fc="#F4F6F8", ec=COLORS["gray"], lw=1.2))
    # cell state line across the top, from c_{t-1} to c_t
    ax.annotate("", xy=(9.3, 3.8), xytext=(0.7, 3.8), arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=2))
    ax.text(0.15, 4.1, r"$c_{t-1}$", fontsize=8.5, color=COLORS["accent"])
    ax.text(9.15, 4.1, r"$c_t$", fontsize=8.5, color=COLORS["accent"])
    ax.text(5.0, 4.05, "cell state, updated by addition", ha="center", fontsize=7.5, color=COLORS["accent"])
    # input bus carrying x_t and h_{t-1} to every gate
    bus_y = 1.0
    ax.annotate("", xy=(1.2, bus_y), xytext=(0.2, bus_y), arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=1.2))
    ax.plot([1.2, 7.0], [bus_y, bus_y], color=COLORS["gray"], lw=1.2)
    ax.text(0.15, 0.55, r"$x_t,\ h_{t-1}$", fontsize=8)

    def gate(x, label, name, color, reads_out=False):
        ax.add_patch(plt.Circle((x, 2.2), 0.42, fc="white", ec=color, lw=1.6))
        ax.text(x, 2.2, label, ha="center", va="center", fontsize=8, color=color)
        ax.text(x - 0.55, 2.2, name, ha="right", va="center", fontsize=7.5, color=color)
        ax.annotate("", xy=(x, 1.78), xytext=(x, bus_y), arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=1.0))
        if not reads_out:
            ax.annotate("", xy=(x, 3.58), xytext=(x, 2.62), arrowprops=dict(arrowstyle="->", color=color, lw=1.2))
        else:
            ax.annotate("", xy=(x, 2.62), xytext=(x, 3.58), arrowprops=dict(arrowstyle="->", color=color, lw=1.2))

    gate(2.6, "f", "forget", COLORS["attack"])
    gate(4.6, "i", "input", COLORS["green"])
    gate(7.0, "o", "output", COLORS["normal"], reads_out=True)
    ax.text(7.12, 3.1, r"$\tanh(c_t)$", fontsize=7, color=COLORS["normal"])
    ax.annotate("", xy=(9.7, 2.2), xytext=(7.42, 2.2), arrowprops=dict(arrowstyle="->", color=COLORS["normal"], lw=1.4))
    ax.text(9.2, 2.4, r"$h_t$", fontsize=8.5, color=COLORS["normal"])
    save(fig, "u06-lstm-cell")


def log_pr():
    """Precision and recall of the n-gram and LSTM next-event detectors as g varies."""
    d = load("lab06-log-lstm")
    g = d["g_values"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    ax1.plot(g, d["ngram_recall"], "s--", color=COLORS["attack"], label="n-gram")
    ax1.plot(g, d["lstm_recall"], "o-", color=COLORS["normal"], label="LSTM")
    ax1.set_title("(a) recall", fontsize=9)
    ax1.set_xlabel("top-g threshold")
    ax1.set_ylabel("rate")
    ax1.set_xticks(g)
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="lower left")
    ax2.plot(g, d["ngram_precision"], "s--", color=COLORS["attack"], label="n-gram")
    ax2.plot(g, d["lstm_precision"], "o-", color=COLORS["normal"], label="LSTM")
    ax2.set_title("(b) precision", fontsize=9)
    ax2.set_xlabel("top-g threshold")
    ax2.set_xticks(g)
    save(fig, "u06-log-pr")


# ------------------------------------------------------------------ Lesson 6.3

def mdp_network():
    """The eight-host MDP with its monitored host, target, and optimal route."""
    d = load("lab06-qlearning")
    names = d["names"]
    edges = d["edges"]
    opt = d["opt_path"]
    pos = {0: (0, 1), 1: (1.3, 2), 2: (1.3, 0), 3: (2.6, 2.4), 4: (2.6, 1.05),
           5: (2.6, 0), 6: (3.9, 1.75), 7: (5.0, 1.2)}
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.set_xlim(-0.6, 6.2)
    ax.set_ylim(-0.6, 3.1)
    ax.axis("off")
    opt_edges = set(zip(opt[:-1], opt[1:])) | set(zip(opt[1:], opt[:-1]))
    for a, b in edges:
        on = (a, b) in opt_edges
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]],
                color=COLORS["green"] if on else COLORS["light"],
                lw=2.4 if on else 1.2, zorder=1)
    for h, (x, y) in pos.items():
        if h == d["monitored"]:
            c = COLORS["attack"]
        elif h == d["target"]:
            c = COLORS["green"]
        elif h == d["start"]:
            c = COLORS["accent"]
        else:
            c = COLORS["normal"]
        ax.scatter([x], [y], s=430, color=c, zorder=3, edgecolors="white", linewidths=1.3)
        ax.text(x, y, str(h), ha="center", va="center", color="white", fontsize=9, zorder=4)
    ax.text(pos[0][0], pos[0][1] - 0.38, "start", ha="center", fontsize=7.5, color=COLORS["accent"])
    ax.text(pos[4][0], pos[4][1] - 0.38, "monitored", ha="center", fontsize=7.5, color=COLORS["attack"])
    ax.text(pos[7][0], pos[7][1] - 0.38, "target", ha="center", fontsize=7.5, color=COLORS["green"])
    route = ", ".join(str(h) for h in opt)
    label = f"optimal route ({route})"
    if d["learned_path"] == opt:
        label += ", also the most common learned route"
    ax.plot([], [], color=COLORS["green"], lw=2.4, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    save(fig, "u06-mdp-network")


def q_curve():
    """Smoothed return per episode: random tie-breaking versus deterministic first-index."""
    d = load("lab06-qlearning")
    rnd = d["smoothed_random"]
    fst = d["smoothed_first"]
    x = np.arange(len(rnd)) + 100
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.plot(x, rnd, color=COLORS["green"], label="random tie-breaking")
    ax.plot(np.arange(len(fst)) + 100, fst, color=COLORS["attack"], label="first-index tie-breaking, zero init")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return (smoothed over 100 episodes)")
    ax.legend(loc="center right")
    save(fig, "u06-q-curve")


def epsilon_sweep():
    """Final mean return as a function of the exploration rate epsilon."""
    d = load("lab06-qlearning")
    eps = d["eps_values"]
    vals = d["eps_final"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    bars = ax.bar([str(e) for e in eps], vals, color=COLORS["normal"], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xlabel("Exploration rate epsilon")
    ax.set_ylabel("Mean return, last 200 episodes")
    ax.set_ylim(0, max(vals) * 1.2)
    save(fig, "u06-epsilon")


if __name__ == "__main__":
    convolution_diagram()
    cnn_params()
    cnn_filters()
    transfer_curve()
    log_window()
    lstm_cell()
    log_pr()
    mdp_network()
    q_curve()
    epsilon_sweep()

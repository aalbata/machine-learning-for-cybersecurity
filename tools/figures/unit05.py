"""Figures for Unit 5."""

import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from figstyle import COLORS, ROOT, WIDTH, save

RES = ROOT / "labs" / "results"


def lab(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Lesson 5.1

def network():
    """The 2-2-1 network of the worked example, with its weights and forward-pass values."""
    x = np.array([1.0, 2.0])
    W1 = np.array([[0.5, -0.2], [0.3, 0.4]])
    b1 = np.array([0.1, -0.1])
    w2 = np.array([0.6, -0.5])
    b2 = 0.2
    z = W1 @ x + b1
    h = np.maximum(0, z)
    a = w2 @ h + b2
    p = 1 / (1 + np.exp(-a))

    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.axis("off")
    pos_in = [(1.2, 4.3), (1.2, 1.7)]
    pos_h = [(5.0, 4.3), (5.0, 1.7)]
    pos_o = (8.6, 3.0)
    r = 0.55

    def node(xy, text, color, size=8.5):
        ax.add_patch(Circle(xy, r, fc="white", ec=color, lw=1.4, zorder=3))
        ax.text(*xy, text, ha="center", va="center", fontsize=size, zorder=4)

    def edge(p0, p1, label, frac, dy):
        d = np.subtract(p1, p0) / np.hypot(*np.subtract(p1, p0))
        start, end = np.add(p0, d * (r + 0.05)), np.subtract(p1, d * (r + 0.05))
        ax.add_patch(FancyArrowPatch(tuple(start), tuple(end), arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                     color=COLORS["gray"], shrinkA=0, shrinkB=0, zorder=1))
        mx, my = p0[0] + frac * (p1[0] - p0[0]), p0[1] + frac * (p1[1] - p0[1])
        ax.text(mx, my + dy, label, ha="center", va="center", fontsize=8.5, color=COLORS["accent"],
                bbox=dict(fc="white", ec="none", pad=0.5), zorder=2)

    for i, xy in enumerate(pos_in):
        node(xy, f"$x_{i + 1}$\n{x[i]:g}", COLORS["normal"])
    for j, xy in enumerate(pos_h):
        node(xy, f"$h_{j + 1}$\n{h[j]:g}", COLORS["accent"])
        ax.text(xy[0], xy[1] - r - 0.3, f"$z_{j + 1}$ = {z[j]:g}, $b_{j + 1}$ = {b1[j]:g}", ha="center",
                va="top", fontsize=8)
    node(pos_o, f"$p$\n{p:.4f}", COLORS["attack"], size=7.5)
    ax.text(pos_o[0], pos_o[1] - r - 0.3, f"$a$ = {a:g}, $c$ = {b2:g}", ha="center", va="top", fontsize=8)
    fracs = {(0, 0): (0.25, 0.25), (0, 1): (0.22, 0.0), (1, 0): (0.22, 0.0), (1, 1): (0.25, -0.25)}
    for j in range(2):
        for i in range(2):
            f, dy = fracs[(i, j)]
            edge(pos_in[i], pos_h[j], f"{W1[j, i]:g}", 0.3 if i == j else 0.27, dy)
        edge(pos_h[j], pos_o, f"{w2[j]:g}", 0.45, 0.25 if j == 0 else -0.25)
    ax.text(1.2, 5.6, "input", ha="center", fontsize=9, color=COLORS["gray"])
    ax.text(5.0, 5.6, "hidden (ReLU)", ha="center", fontsize=9, color=COLORS["gray"])
    ax.text(8.6, 4.3, "output (sigmoid)", ha="center", fontsize=9, color=COLORS["gray"])
    save(fig, "u05-network")
    return z, h, a, p


def activations():
    """Sigmoid, tanh and ReLU and their derivatives."""
    t = np.linspace(-4, 4, 401)
    sig = 1 / (1 + np.exp(-t))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
    styles = [("sigmoid", sig, sig * (1 - sig), COLORS["normal"], "-"),
              ("tanh", np.tanh(t), 1 - np.tanh(t) ** 2, COLORS["green"], "--"),
              ("ReLU", np.maximum(0, t), (t > 0).astype(float), COLORS["attack"], "-")]
    for name, f, df, c, ls in styles:
        axes[0].plot(t, f, ls, color=c, label=name)
        if name == "ReLU":
            axes[1].plot(t[t < 0], df[t < 0], ls, color=c, label=name)
            axes[1].plot(t[t > 0], df[t > 0], ls, color=c)
        else:
            axes[1].plot(t, df, ls, color=c, label=name)
    axes[0].set_ylim(-1.2, 4.2)
    axes[0].set_title("(a) activation g(z)", fontsize=9.5)
    axes[1].set_title("(b) derivative g'(z)", fontsize=9.5)
    axes[1].set_ylim(-0.05, 1.1)
    for ax in axes:
        ax.set_xlabel("pre-activation z")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "u05-activations")


def xor_training():
    """Decision boundary of the 2-16-1 network of Lab 5a at four points during training."""
    L = lab("lab05-backprop")
    d = L["data"]
    X = np.array(d["X"])
    Y = np.array(d["Y"])
    g = np.array(d["grid"])
    G1, G2 = np.meshgrid(g, g)
    steps = d["snap_steps"]
    losses = d["losses"]
    accs = d["accs"]
    fig, axes = plt.subplots(1, len(steps), figsize=(WIDTH, 2.6), sharey=True)
    for ax, s in zip(axes, steps):
        P = np.array(d["snapshots"][str(s)])
        ax.contourf(G1, G2, P, levels=[0, 0.5, 1], colors=["#E3EAF2", "#F4E1DB"], rasterized=True)
        ax.contour(G1, G2, P, levels=[0.5], colors=COLORS["accent"], linewidths=1)
        ax.scatter(X[Y == 0, 0], X[Y == 0, 1], s=3, color=COLORS["normal"], lw=0, rasterized=True)
        ax.scatter(X[Y == 1, 0], X[Y == 1, 1], s=3, color=COLORS["attack"], lw=0, rasterized=True)
        ax.set_title(f"step {s}", fontsize=9)
        ax.text(0.5, -0.36, f"loss {losses[s]:.3f}, accuracy {accs[s]:.2f}", transform=ax.transAxes,
                ha="center", va="top", fontsize=7.5)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.set_xlabel("$x_1$", labelpad=1)
        ax.set_aspect("equal")
        ax.grid(False)
    axes[0].set_ylabel("$x_2$")
    fig.tight_layout()
    save(fig, "u05-xor-training")


# ---------------------------------------------------------------- Lesson 5.2

def curves_and_optimizers():
    """Training and validation loss of the MLP, and training loss under three optimizers, Lab 5b."""
    L = lab("lab05-mlp-autoencoder")
    d, r = L["data"], L["results"]
    h = d["mlp_hist"]
    ep = np.arange(1, len(h["train"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    ax = axes[0]
    ax.plot(ep, h["train"], color=COLORS["accent"], label="training")
    ax.plot(ep, h["val"], color=COLORS["gold"], label="validation")
    be = r["mlp_best_epoch"]
    ax.plot([be], [h["val"][be - 1]], "o", color=COLORS["attack"], ms=6, zorder=4)
    ax.annotate(f"lowest validation loss\n(epoch {be})", (be, h["val"][be - 1]), xytext=(12, 0.045), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=COLORS["gray"], lw=0.7))
    ax.set_title("(a) MLP with Adam, 64-64 hidden units", fontsize=9.5)
    ax.set_xlabel(f"epoch ({r['iters_per_epoch']} iterations each)")
    ax.set_ylabel("cross-entropy")
    ax.set_ylim(0, 0.08)
    ax.legend(loc="upper right")
    ax = axes[1]
    cols = {"SGD, lr 0.1": COLORS["normal"], "SGD with momentum 0.9, lr 0.01": COLORS["green"],
            "Adam, lr 0.001": COLORS["accent"]}
    for name, tr in d["opt_hist"].items():
        ax.plot(np.arange(1, len(tr) + 1), tr, color=cols[name], label=name)
    ax.set_title("(b) training loss, three optimizers", fontsize=9.5)
    ax.set_xlabel(f"epoch ({r['iters_per_epoch']} iterations each)")
    ax.set_ylim(0, 0.11)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "u05-curves-optimizers")


def overfitting():
    """A large network on 600 training records: training and validation loss, Lab 5b."""
    L = lab("lab05-mlp-autoencoder")
    d = L["data"]
    oh = d["over_hist"]
    be = d["over_best_epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    ax = axes[0]
    h = oh["no regularization"]
    ep = np.arange(1, len(h["train"]) + 1)
    ax.plot(ep, h["train"], color=COLORS["accent"], label="training")
    ax.plot(ep, h["val"], color=COLORS["gold"], label="validation")
    b = be["no regularization"]
    ax.axvline(b, color=COLORS["attack"], ls="--", lw=0.9)
    ax.text(b + 6, 0.2, f"early stopping\nepoch {b}", fontsize=8, color=COLORS["attack"], va="top")
    ax.set_title("(a) no regularization", fontsize=9.5)
    ax.set_xlabel("epoch (one full-batch iteration each)")
    ax.set_ylabel("cross-entropy")
    ax.set_ylim(0, 0.22)
    ax.legend(loc="upper right")
    ax = axes[1]
    cols = {"no regularization": COLORS["gold"], "weight decay 0.01": COLORS["green"], "dropout 0.5": COLORS["purple"]}
    for name, hh in oh.items():
        ax.plot(ep, hh["val"], color=cols[name], label=name)
    ax.set_title("(b) validation loss with and without regularization", fontsize=9.5)
    ax.set_xlabel("epoch (one full-batch iteration each)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "u05-overfitting")


# ---------------------------------------------------------------- Lesson 5.3

def autoencoder_diagram():
    """The autoencoder of Lab 5b: 11 inputs, 32 hidden units, a 3-unit code, and back."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, 5)
    ax.axis("off")
    layers = [(1.0, 11, "input x\n11 features", COLORS["normal"]), (3.0, 32, "32 ReLU", COLORS["gray"]),
              (5.0, 3, "code\n3 units", COLORS["attack"]), (7.0, 32, "32 ReLU", COLORS["gray"]),
              (9.0, 11, "reconstruction\n$\\hat{x}$, 11 values", COLORS["normal"])]
    for xc, n, label, col in layers:
        hgt = 0.08 * n + 0.4
        ax.add_patch(FancyBboxPatch((xc - 0.35, 2.5 - hgt / 2), 0.7, hgt, boxstyle="round,pad=0.05",
                                    fc="white", ec=col, lw=1.4))
        ax.text(xc, 2.5 - hgt / 2 - 0.25, label, ha="center", va="top", fontsize=8.5)
    for (x0, *_), (x1, *_) in zip(layers[:-1], layers[1:]):
        ax.add_patch(FancyArrowPatch((x0 + 0.45, 2.5), (x1 - 0.45, 2.5), arrowstyle="-|>", mutation_scale=10,
                                     color=COLORS["gray"], lw=1))
    ax.text(3.0, 4.75, "encoder", ha="center", fontsize=9.5, color=COLORS["accent"])
    ax.text(7.0, 4.75, "decoder", ha="center", fontsize=9.5, color=COLORS["accent"])
    ax.plot([1.0, 5.0], [4.55, 4.55], color=COLORS["accent"], lw=0.8)
    ax.plot([5.0, 9.0], [4.4, 4.4], color=COLORS["accent"], lw=0.8)
    ax.text(5.0, -0.45, "anomaly score: squared reconstruction error  $\\|x - \\hat{x}\\|^2$",
            ha="center", fontsize=9)
    save(fig, "u05-autoencoder")


def recon_histogram():
    """Reconstruction error of normal and attack test records, with the threshold for 100 alerts, Lab 5b."""
    L = lab("lab05-mlp-autoencoder")
    d, r = L["data"], L["results"]
    bins = np.array(d["hist_bins"])
    hn = np.array(d["hist_normal"], float)
    ha = np.array(d["hist_attack"], float)
    widths = np.diff(bins)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.stairs(hn / hn.sum(), bins, fill=True, color=COLORS["normal"], alpha=0.55, label=f"normal ({int(hn.sum()):,} records)")
    ax.stairs(ha / ha.sum(), bins, fill=True, color=COLORS["attack"], alpha=0.55, label=f"attack ({int(ha.sum())} records)")
    ax.axvline(d["thr_ae"], color=COLORS["accent"], ls="--", lw=1)
    ax.text(d["thr_ae"] * 1.1, 0.13, f"threshold for 100 alerts\n({d['thr_ae']:.1f})", fontsize=8.5, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("squared reconstruction error (standardized units, log scale)")
    ax.set_ylabel("share of records per bin")
    ax.set_ylim(0, 0.14)
    ax.set_xlim(0.01, bins[-1])
    ax.legend(loc="upper left")
    save(fig, "u05-recon-histogram")


def ae_vs_iforest():
    """AP of five detectors and recall per family at the budget, Lab 5b."""
    L = lab("lab05-mlp-autoencoder")
    d, r = L["data"], L["results"]
    ap = d["ap"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    names = ["logistic regression", "MLP", "autoencoder", "isolation forest", "PCA"]
    cols = [COLORS["accent"], COLORS["accent"], COLORS["attack"], COLORS["normal"], COLORS["gray"]]
    yy = np.arange(len(names))[::-1]
    ax.barh(yy, [ap[n] for n in names], color=cols, height=0.6)
    for yi, n in zip(yy, names):
        ax.text(ap[n] + 0.01, yi, f"{ap[n]:.2f}", va="center", fontsize=8.5)
    ax.axvline(r["test_base_rate"], color=COLORS["gray"], ls=":", lw=1)
    ax.set_yticks(yy)
    ax.set_yticklabels(["logistic regression\n(supervised)", "MLP (supervised)", "autoencoder", "isolation forest",
                        "PCA, 3 components"])
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("AP on days 10 to 13")
    ax.set_title("(a) average precision", fontsize=9.5)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    fams = ["dos", "scan", "bruteforce", "exfil", "c2beacon"]
    fr = d["family_recall"]
    x = np.arange(len(fams))
    ax.bar(x - 0.2, [fr["autoencoder"][f] for f in fams], 0.38, color=COLORS["attack"], label="autoencoder")
    ax.bar(x + 0.2, [fr["isolation forest"][f] for f in fams], 0.38, color=COLORS["normal"], label="isolation forest")
    ax.set_xticks(x)
    ax.set_xticklabels(fams, fontsize=8.5, rotation=30, ha="right")
    ax.set_ylabel("recall at 100 alerts")
    ax.set_ylim(0, 1)
    ax.set_title("(b) recall per family, budget of 100", fontsize=9.5)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "u05-ae-vs-iforest")


if __name__ == "__main__":
    print(network())
    activations()
    xor_training()
    curves_and_optimizers()
    overfitting()
    autoencoder_diagram()
    recon_histogram()
    ae_vs_iforest()

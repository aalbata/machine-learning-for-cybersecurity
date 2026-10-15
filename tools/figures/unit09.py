"""Figures for Unit 9."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figstyle import COLORS, WIDTH, save

RESULTS = Path(__file__).resolve().parent.parent.parent / "labs" / "results"


def load(lab):
    return json.loads((RESULTS / f"{lab}.json").read_text(encoding="utf-8"))


def _box(ax, x, y, w, h, text, ec, fs=8.5, fc="white", lw=1.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3)


def _arrow(ax, x0, y0, x1, y1, color=None, lw=1.1, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10,
                                 color=color or COLORS["gray"], lw=lw, ls=ls, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))


def faceswap():
    """Lesson 9.1: shared-encoder autoencoders for face swapping."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    ax.text(2.4, 4.2, "Training", ha="center", fontsize=9, color=COLORS["gray"])
    ax.text(7.9, 4.2, "Swapping", ha="center", fontsize=9, color=COLORS["gray"])
    ax.plot([5.3, 5.3], [0.2, 4.2], color=COLORS["light"], lw=1)
    # training
    _box(ax, 0.7, 3.1, 1.1, 0.7, "faces\nof A", COLORS["attack"], fs=8)
    _box(ax, 0.7, 1.1, 1.1, 0.7, "faces\nof B", COLORS["normal"], fs=8)
    _box(ax, 2.4, 2.1, 1.2, 1.0, "shared\nencoder E", COLORS["accent"], fs=8)
    _box(ax, 4.2, 3.1, 1.5, 0.7, "decoder D_A", COLORS["attack"], fs=8)
    _box(ax, 4.2, 1.1, 1.5, 0.7, "decoder D_B", COLORS["normal"], fs=8)
    _arrow(ax, 1.25, 3.0, 1.8, 2.35, COLORS["attack"])
    _arrow(ax, 1.25, 1.2, 1.8, 1.85, COLORS["normal"])
    _arrow(ax, 3.0, 2.35, 3.45, 3.0, COLORS["attack"])
    _arrow(ax, 3.0, 1.85, 3.45, 1.2, COLORS["normal"])
    ax.text(4.2, 3.62, "reconstruct A", ha="center", fontsize=7.5, color=COLORS["attack"])
    ax.text(4.2, 0.58, "reconstruct B", ha="center", fontsize=7.5, color=COLORS["normal"])
    # swapping
    _box(ax, 6.1, 2.1, 1.1, 0.7, "frame\nof B", COLORS["normal"], fs=8)
    _box(ax, 7.6, 2.1, 1.2, 1.0, "shared\nencoder E", COLORS["accent"], fs=8)
    _box(ax, 9.15, 2.1, 1.5, 0.7, "decoder D_A", COLORS["attack"], fs=8)
    _arrow(ax, 6.65, 2.1, 7.0, 2.1)
    _arrow(ax, 8.2, 2.1, 8.4, 2.1)
    ax.text(8.35, 1.1, "A's identity with B's pose and\nexpression, blended into B's frame", ha="center",
            fontsize=7.5, color=COLORS["accent"])
    save(fig, "u09-faceswap")


def gan():
    """Lesson 9.1: the GAN training loop."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    _box(ax, 0.8, 2.6, 1.2, 0.7, "noise z", COLORS["gray"], fs=8.5)
    _box(ax, 2.8, 2.6, 1.6, 0.8, "generator G", COLORS["attack"])
    _box(ax, 5.0, 2.6, 1.5, 0.7, "sample G(z)", COLORS["attack"], fs=8.5)
    _box(ax, 5.0, 0.9, 1.5, 0.7, "real image x", COLORS["normal"], fs=8.5)
    _box(ax, 7.4, 1.75, 2.0, 0.9, "discriminator D", COLORS["accent"])
    _box(ax, 9.4, 1.75, 1.0, 0.8, "P(real)", COLORS["gray"], fs=8.5)
    _arrow(ax, 1.4, 2.6, 2.0, 2.6)
    _arrow(ax, 3.6, 2.6, 4.25, 2.6)
    _arrow(ax, 5.75, 2.5, 6.4, 1.95)
    _arrow(ax, 5.75, 1.0, 6.4, 1.55)
    _arrow(ax, 8.4, 1.75, 8.9, 1.75)
    _arrow(ax, 7.4, 2.25, 3.2, 3.05, COLORS["attack"], ls="--", rad=0.25)
    ax.text(5.4, 3.38, "gradient: make D call G(z) real", fontsize=7.5, color=COLORS["attack"], ha="center")
    ax.text(7.4, 0.55, "update D to tell real\nfrom generated", fontsize=7.5, color=COLORS["accent"], ha="center")
    save(fig, "u09-gan")


def diffusion():
    """Lesson 9.1: signal and noise coefficients of the DDPM forward process, linear schedule of Ho et al."""
    T = 1000
    beta = np.linspace(1e-4, 0.02, T)
    abar = np.cumprod(1 - beta)
    t = np.arange(1, T + 1)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.plot(t, np.sqrt(abar), color=COLORS["accent"], label="signal coefficient sqrt(alpha-bar_t)")
    ax.plot(t, np.sqrt(1 - abar), "--", color=COLORS["attack"], label="noise coefficient sqrt(1 - alpha-bar_t)")
    for tt in (100, 500, 1000):
        v = np.sqrt(abar[tt - 1])
        ax.plot([tt], [v], "o", color=COLORS["accent"], ms=4)
        ax.annotate(f"{v:.2g}" if v < 0.01 else f"{v:.2f}", (tt, v), xytext=(tt - 15, v + 0.07), fontsize=8,
                    ha="right" if tt == 1000 else "left")
    ax.set_xlabel("Diffusion step t")
    ax.set_ylabel("Coefficient")
    ax.set_xlim(0, 1010)
    ax.set_ylim(-0.02, 1.08)
    ax.legend(loc="center right")
    save(fig, "u09-diffusion")


def examples():
    """Lesson 9.2: one CIFAR-10 image and its three simulated fakes (Lab 9)."""
    x = load("lab09-fingerprints")["data"]
    names = [("example_original", "original")] + [(f"example_{g}", g.replace("transposed", "transposed conv.")) for g in x["generators"]]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.0))
    for ax, (key, title) in zip(axes, names):
        ax.imshow(np.array(x[key], dtype=np.uint8), interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    save(fig, "u09-examples")


def spectra():
    """Lesson 9.2: mean azimuthally averaged spectra of real and simulated fake images (Lab 9)."""
    x = load("lab09-fingerprints")["data"]
    f = np.array(x["freq"])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.2))
    ax.plot(f, x["spectrum_real"], "k-", lw=2, label="real")
    styles = {"nearest": (COLORS["attack"], "--"), "bilinear": (COLORS["normal"], "-."),
              "transposed": (COLORS["green"], ":")}
    for g in x["generators"]:
        c, ls = styles[g]
        ax.plot(f, x[f"spectrum_{g}"], ls, color=c, lw=1.8, label=f"{g} upsampling" if g != "transposed" else "transposed convolution")
    ax.set_xlabel("Spatial frequency (cycles per pixel)")
    ax.set_ylabel("Mean log magnitude")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 0.5)
    save(fig, "u09-spectra")


def generalization():
    """Lesson 9.2: 3-by-3 generalization matrices of AUC (Lab 9)."""
    x = load("lab09-fingerprints")["data"]
    gens = x["generators"]
    labels = ["nearest", "bilinear", "transposed"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1))
    for ax, key, title in ((axes[0], "auc_lr", "(a) logistic regression on spectra"), (axes[1], "auc_cnn", "(b) CNN on pixels")):
        M = np.array(x[key])
        im = ax.imshow(M, vmin=0, vmax=1, cmap="RdBu")
        for i in range(3):
            for j in range(3):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}" if v >= 0.005 else f"{v:.4f}", ha="center", va="center", fontsize=9,
                        color="white" if (v > 0.85 or v < 0.15) else "black")
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("Tested on")
        if key == "auc_lr":
            ax.set_ylabel("Trained on")
        else:
            ax.set_yticklabels([])
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("AUC")
    save(fig, "u09-generalization")


def manifest():
    """Lesson 9.3: structure of a C2PA Manifest and its validation."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.2, 0.3), 5.6, 3.6, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#F4F6F8", ec=COLORS["accent"], lw=1.2))
    ax.text(0.4, 3.65, "C2PA Manifest (embedded in the asset)", fontsize=8.5, color=COLORS["accent"])
    _box(ax, 3.0, 2.6, 5.0, 1.3, "", COLORS["normal"])
    ax.text(0.65, 3.05, "Claim", fontsize=8.5, color=COLORS["normal"])
    for k, t in enumerate(["capture\ndevice", "edit\nactions", "ingre-\ndients", "hard\nbinding\n(hash)"]):
        _box(ax, 1.15 + k * 1.25, 2.45, 1.1, 0.75, t, COLORS["gray"], fs=7.3)
    _box(ax, 3.0, 1.05, 5.0, 0.8, "Claim signature (signer's X.509 credential)", COLORS["attack"], fs=8)
    _box(ax, 7.8, 3.1, 3.2, 0.8, "asset content (image, video)", COLORS["gray"], fs=8)
    _box(ax, 7.8, 1.5, 3.2, 1.2, "validator: recompute hash,\ncheck signature and\ncertificate chain", COLORS["accent"], fs=7.8)
    _arrow(ax, 6.2, 3.0, 5.55, 2.6, COLORS["gray"])
    ax.text(5.95, 2.55, "hash", fontsize=7.5, color=COLORS["gray"], ha="left", va="top")
    _arrow(ax, 5.55, 1.2, 6.2, 1.45, COLORS["gray"])
    ax.text(7.8, 0.35, "soft binding (watermark or fingerprint)\nfinds the manifest if it is stripped", ha="center",
            fontsize=7.3, color=COLORS["gray"])
    save(fig, "u09-manifest")


def watermark_z():
    """Lesson 9.3: green-list z statistic against text length, equation (zscore)."""
    gamma = 0.25
    T = np.arange(5, 401)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    for frac, ls in ((0.30, ":"), (0.35, "-."), (0.45, "-")):
        z = (frac * T - gamma * T) / np.sqrt(T * gamma * (1 - gamma))
        ax.plot(T, z, ls, color=COLORS["accent"], label=f"green fraction {frac:.2f}")
    ax.axhline(4, color=COLORS["attack"], ls="--", lw=1)
    ax.text(110, 4.2, "threshold z = 4", ha="left", fontsize=8, color=COLORS["attack"])
    ax.axhline(0, color=COLORS["gray"], lw=0.8)
    z_ex = (90 - gamma * 200) / np.sqrt(200 * gamma * (1 - gamma))
    ax.plot([200], [z_ex], "o", color=COLORS["attack"], zorder=4)
    ax.annotate(f"worked example\nz = {z_ex:.2f}", (200, z_ex), xytext=(230, 2.0), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=COLORS["gray"], lw=0.8))
    ax.set_xlabel("Text length T (tokens)")
    ax.set_ylabel("Detection statistic z")
    ax.set_xlim(0, 400)
    ax.legend(loc="upper left")
    save(fig, "u09-watermark-z")


def verification():
    """Lesson 9.3: verification procedure for payment and access requests."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    _box(ax, 1.0, 2.2, 1.6, 0.9, "request\n(email, call,\nvideo, chat)", COLORS["gray"], fs=7.8)
    _box(ax, 3.3, 2.2, 2.0, 1.2, "unusual, urgent,\nsecret, above\nthreshold, new\nbeneficiary?", COLORS["accent"], fs=7.5)
    _box(ax, 3.3, 0.4, 2.0, 0.55, "normal processing", COLORS["gray"], fs=7.8)
    _box(ax, 5.95, 3.3, 2.5, 0.75, "call back on a number\nfrom a trusted directory", COLORS["normal"], fs=7.6)
    _box(ax, 5.95, 2.2, 2.5, 0.75, "confirm through a\nsecond channel", COLORS["normal"], fs=7.6)
    _box(ax, 5.95, 1.1, 2.5, 0.75, "second approver\nverifies independently", COLORS["normal"], fs=7.6)
    _box(ax, 8.8, 2.2, 1.6, 0.9, "release or\nescalate and\nreport", COLORS["green"], fs=7.8)
    _arrow(ax, 1.8, 2.2, 2.3, 2.2)
    _arrow(ax, 3.3, 1.6, 3.3, 0.68)
    ax.text(3.4, 1.15, "no", fontsize=7.5, color=COLORS["gray"])
    _arrow(ax, 4.3, 2.4, 4.7, 3.2)
    _arrow(ax, 4.3, 2.2, 4.7, 2.2)
    _arrow(ax, 4.3, 2.0, 4.7, 1.2)
    ax.text(4.6, 1.95, "yes", fontsize=7, color=COLORS["gray"], ha="center", va="center")
    for y in (3.3, 2.2, 1.1):
        _arrow(ax, 7.2, y, 8.0, 2.2 + (y - 2.2) * 0.3)
    # the failure in the Hong Kong case: a video call accepted as confirmation
    _arrow(ax, 1.4, 2.7, 8.3, 2.75, COLORS["attack"], ls="--", rad=-0.62)
    ax.text(4.9, 5.2, "failure mode: a call set up by the requester accepted as confirmation", ha="center",
            fontsize=7.5, color=COLORS["attack"])
    save(fig, "u09-verification")


if __name__ == "__main__":
    faceswap()
    gan()
    diffusion()
    manifest()
    watermark_z()
    verification()
    examples()
    spectra()
    generalization()

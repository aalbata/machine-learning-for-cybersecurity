"""Figures for Unit 8."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.stats import norm

from figstyle import COLORS, WIDTH, save

RESULTS = Path(__file__).resolve().parent.parent.parent / "labs" / "results"


def load(lab):
    return json.loads((RESULTS / f"{lab}.json").read_text(encoding="utf-8"))


def _box(ax, x, y, w, h, text, ec, fs=8.5, fc="white"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3)


def _arrow(ax, x0, y0, x1, y1, color=None, lw=1.1, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10,
                                 color=color or COLORS["gray"], lw=lw, ls=ls, zorder=1))


def poisoning_entry():
    """Lesson 8.1: where poisoned data enters a detector's training pipeline."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, 4.9)
    ax.axis("off")
    rows = [
        (4.3, "Data collection (traffic,\nsubmitted samples, feeds)", "training data control"),
        (3.1, "Labeling (analysts,\nengines, earlier detectors)", "label control"),
        (1.9, "Retraining on data\nobserved in deployment", "training data control,\nclean-label possible"),
        (0.7, "Pretrained model or\noutsourced training", "model or source\ncode control"),
    ]
    for y, text, cap in rows:
        _box(ax, 1.55, y, 2.9, 0.9, text, COLORS["normal"], fs=7.8)
        if y > 1:
            ax.text(4.1, y + 0.1, cap, ha="center", va="bottom", fontsize=7.2, color=COLORS["attack"])
        else:
            ax.text(4.5, y - 0.12, cap, ha="center", va="top", fontsize=7.2, color=COLORS["attack"])
    ax.add_patch(FancyBboxPatch((5.35, 1.45), 1.3, 3.3, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=COLORS["accent"], lw=1.2, zorder=2))
    ax.text(6.0, 3.1, "Training\nset", ha="center", va="center", fontsize=8.5, zorder=3)
    for y in (4.3, 3.1, 1.9):
        _arrow(ax, 3.0, y, 5.35, y)
    _box(ax, 7.45, 1.6, 1.2, 0.8, "Training", COLORS["accent"])
    _box(ax, 9.1, 1.6, 1.4, 0.9, "Deployed\ndetector", COLORS["accent"])
    _arrow(ax, 3.0, 0.7, 6.85, 1.45)
    _arrow(ax, 6.65, 2.4, 6.9, 1.95)
    _arrow(ax, 8.05, 1.6, 8.4, 1.6)
    ax.plot([9.1, 9.1, 3.3], [1.15, -0.05, -0.05], ls="--", color=COLORS["gray"], lw=1.0)
    _arrow(ax, 3.3, -0.05, 3.3, 1.45, ls="--")
    ax.text(6.2, -0.15, "traffic seen in deployment feeds the next training run", fontsize=7.2,
            color=COLORS["gray"], ha="center", va="top")
    save(fig, "u08-poisoning-entry")


def label_flipping():
    """Lesson 8.1: random and targeted label flipping (Lab 8a)."""
    d = load("lab08-poisoning")
    r, x = d["results"], d["data"]
    frac = 100 * np.array(x["fractions"])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for kind, name, color, mk in (("rf", "random forest", COLORS["accent"], "o"),
                                  ("lr", "logistic regression", COLORS["normal"], "s")):
        ax.fill_between(frac, x[f"ap_flip_{kind}_min"], x[f"ap_flip_{kind}_max"], color=color, alpha=0.15, lw=0)
        ax.plot(frac, x[f"ap_flip_{kind}"], marker=mk, color=color, label=name, ms=4)
    ax.set_xlabel("Training attacks relabeled normal at random (%)")
    ax.set_ylabel("Test average precision")
    ax.set_ylim(0.4, 0.8)
    ax.legend(loc="upper right")
    ax.set_title("(a) random flipping", loc="left")
    ax = axes[1]
    pos = np.arange(2)
    w = 0.36
    clean = [r["recall_bf_lr_clean"], r["recall_bf_rf_clean"]]
    flipped = [r["recall_bf_lr_flipped"], r["recall_bf_rf_flipped"]]
    ax.bar(pos - w / 2, clean, w, color=COLORS["normal"], label="clean labels")
    ax.bar(pos + w / 2, flipped, w, color=COLORS["attack"], label="brute force relabeled")
    for p, v in zip(list(pos - w / 2) + list(pos + w / 2), clean + flipped):
        ax.text(p, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(pos, ["logistic\nregression", "random\nforest"])
    ax.set_ylabel("Recall on test brute force")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper center", fontsize=7.5, ncol=1)
    ax.grid(axis="x", visible=False)
    ax.set_title("(b) targeted flipping", loc="left")
    fig.tight_layout()
    save(fig, "u08-label-flipping")


def backdoor():
    """Lesson 8.1: attack success rate and clean AP against the number of poisoned records (Lab 8a)."""
    x = load("lab08-poisoning")["data"]
    n = np.array(x["n_poisons"])
    pos = np.arange(len(n))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    for kind, name, color, mk in (("rf", "random forest", COLORS["accent"], "o"),
                                  ("lr", "logistic regression", COLORS["normal"], "s")):
        axes[0].plot(pos, x[f"bd_asr_{kind}"], marker=mk, color=color, label=name, ms=4)
        axes[1].plot(pos, x[f"bd_ap_{kind}"], marker=mk, color=color, label=name, ms=4)
    for ax in axes:
        ax.set_xticks(pos, [str(v) for v in n])
        ax.set_xlabel("Poisoned training records (uneven scale)")
    axes[0].set_ylabel("Attack success rate")
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].legend(loc="center")
    axes[0].set_title("(a) triggered attacks below threshold", loc="left")
    axes[1].set_ylabel("Clean test AP")
    axes[1].set_ylim(0.4, 0.8)
    axes[1].set_title("(b) clean average precision", loc="left")
    fig.tight_layout()
    save(fig, "u08-backdoor")


def filter_recall():
    """Lesson 8.1: poisoned records found by two filters as more records are removed (Lab 8a)."""
    d = load("lab08-poisoning")
    x, r = d["data"], d["results"]
    k = list(x["removed_grid"])
    pos = np.arange(len(k))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.plot(pos, x["caught_oof"], "o-", color=COLORS["accent"], ms=4, label="out-of-fold random forest score")
    ax.plot(pos, x["caught_spectral"], "s-", color=COLORS["attack"], ms=4, label="spectral signature of MLP layer")
    ax.axhline(r["n_poison_def"], color=COLORS["gray"], lw=0.9, ls="--")
    ax.text(0, r["n_poison_def"] + 1.5, f"all {r['n_poison_def']} poisoned records", ha="left", va="bottom",
            fontsize=8, color=COLORS["gray"])
    ax.axvline(k.index(r["n_removed"]), color=COLORS["gray"], lw=0.9, ls=":")
    ax.set_xticks(pos, [str(v) for v in k], fontsize=8)
    ax.set_xlabel("Records labeled normal that the filter removes (uneven scale)")
    ax.set_ylabel("Poisoned records among them")
    ax.set_ylim(-2, r["n_poison_def"] * 1.18)
    ax.legend(loc="center right")
    save(fig, "u08-filter-recall")


def privacy_attacks():
    """Lesson 8.2: four attacks that use query access, and what each produces."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    _box(ax, 1.3, 2.2, 2.3, 1.4, "Deployed model\n(query in, label\nor scores out)", COLORS["accent"], fs=8)
    rows = [
        (3.9, "Model extraction", "a copy of the decision function", COLORS["normal"]),
        (2.75, "Membership inference", "one bit: was this record in training?", COLORS["normal"]),
        (1.6, "Model inversion", "a representative input for a class", COLORS["attack"]),
        (0.45, "Training-data extraction", "verbatim training examples", COLORS["attack"]),
    ]
    for y, name, out, color in rows:
        _box(ax, 4.6, y, 2.7, 0.75, name, color, fs=8.3)
        _arrow(ax, 2.35, 2.2 + (y - 2.2) * 0.2, 3.22, y)
        ax.text(6.15, y, out, ha="left", va="center", fontsize=8)
    ax.text(6.15, 4.45, "Output of the attack", fontsize=8.3, color=COLORS["gray"], ha="left")
    ax.text(4.6, 4.45, "Attack", fontsize=8.3, color=COLORS["gray"], ha="center")
    save(fig, "u08-privacy-attacks")


def mia_roc():
    """Lesson 8.2: ROC curves of two membership attacks on log axes (Lab 8b)."""
    d = load("lab08-privacy")
    x, r = d["data"], d["results"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    f, t = x["roc_loss"]
    ax.plot(f, t, color=COLORS["normal"], label=f"loss threshold (AUC {r['loss_auc']:.2f})")
    f, t = x["roc_cal"]
    ax.plot(f, t, color=COLORS["attack"], label=f"calibrated with reference models (AUC {r['cal_auc']:.2f})")
    ax.plot([1e-4, 1], [1e-4, 1], ":", color=COLORS["gray"], label="random guessing")
    for fp in (0.01, 0.001):
        ax.axvline(fp, color=COLORS["light"], lw=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(1e-4, 1.05)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    save(fig, "u08-mia-roc")


def robustness_curves():
    """Lesson 8.3: robustness curves of a standard and an adversarially trained CNN (Lab 8c)."""
    x = load("lab08-adversarial-training")["data"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    ax.plot(x["eps_grid"], x["curve_standard"], "o-", color=COLORS["normal"], ms=4, label="standard training")
    ax.plot(x["eps_grid"], x["curve_robust"], "s-", color=COLORS["attack"], ms=4, label="PGD adversarial training")
    ax.axvline(0.3, color=COLORS["gray"], ls=":", lw=1)
    ax.text(0.305, 0.55, "training\nbudget", fontsize=7.5, color=COLORS["gray"])
    ax.set_xlabel("L-infinity budget ε (pixel units)")
    ax.set_ylabel("Accuracy under PGD")
    ax.set_ylim(-0.03, 1.13)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=0.1)
    ax.set_title("(a) L-infinity PGD", loc="left")
    ax = axes[1]
    ax.plot(x["l2_grid"], x["l2_standard"], "o-", color=COLORS["normal"], ms=4)
    ax.plot(x["l2_grid"], x["l2_robust"], "s-", color=COLORS["attack"], ms=4)
    ax.set_xticks(x["l2_grid"])
    ax.set_xlabel("L2 budget ε")
    ax.set_ylim(-0.03, 1.13)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title("(b) L2 PGD", loc="left")
    fig.tight_layout()
    save(fig, "u08-robustness-curves")


def smoothing_radius():
    """Lesson 8.3: certified radius of randomized smoothing, equation (radius) with p_B = 1 - p_A."""
    pa = np.linspace(0.5, 0.999, 400)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    for sigma, ls in ((0.12, ":"), (0.25, "-"), (0.5, "--")):
        ax.plot(pa, sigma * norm.ppf(pa), ls, color=COLORS["accent"], label=r"$\sigma_{\mathrm{s}}$" + f" = {sigma}")
    r = 0.25 * norm.ppf(0.9)
    ax.plot([0.9], [r], "o", color=COLORS["attack"], zorder=4)
    ax.annotate(f"worked example\nradius {r:.2f}", (0.9, r), xytext=(0.66, 0.62), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=COLORS["gray"], lw=0.8))
    ax.set_xlabel("Probability of the top class under noise, p_A")
    ax.set_ylabel("Certified L2 radius R")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0, 1.6)
    ax.legend(loc="upper left")
    save(fig, "u08-smoothing-radius")


def dp_sgd_step():
    """Lesson 8.3: clipping per-example gradients and adding Gaussian noise, with illustrative vectors."""
    grads = np.array([[0.6, 0.35], [0.2, 0.75], [-0.35, 0.55], [2.2, 1.1], [0.55, -0.25]])
    C = 1.0
    norms = np.linalg.norm(grads, axis=1)
    clipped = grads * np.minimum(1, C / norms)[:, None]
    total = clipped.sum(0)
    rng = np.random.default_rng(3)
    sigma = 0.6
    cloud = total + rng.normal(0, sigma * C, size=(250, 2))
    noisy = total + np.array([-0.55, 0.45])
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
    lim = (-1.2, 2.7)
    for ax, title in zip(axes, ["(a) per-example gradients", "(b) clipped to norm C", "(c) sum plus noise"]):
        ax.set_xlim(*lim)
        ax.set_ylim(-1.2, 2.7)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.axhline(0, color=COLORS["light"], lw=0.6)
        ax.axvline(0, color=COLORS["light"], lw=0.6)
    for ax, vecs in ((axes[0], grads), (axes[1], clipped)):
        ax.add_patch(Circle((0, 0), C, fill=False, ec=COLORS["gray"], ls="--", lw=0.9))
        for i, v in enumerate(vecs):
            color = COLORS["attack"] if norms[i] > C else COLORS["normal"]
            ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))
    axes[0].text(0.72, -0.95, "radius C", fontsize=7.5, color=COLORS["gray"])
    ax = axes[2]
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(-0.6, 3.6)
    ax.scatter(cloud[:, 0], cloud[:, 1], s=3, color=COLORS["light"], zorder=1)
    ax.annotate("", xy=total, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=COLORS["accent"], lw=1.6))
    ax.annotate("", xy=noisy, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=COLORS["attack"], lw=1.4))
    ax.text(total[0] + 0.05, total[1] - 0.35, "sum", fontsize=7.5, color=COLORS["accent"])
    ax.text(noisy[0] - 0.95, noisy[1] + 0.12, "noisy sum", fontsize=7.5, color=COLORS["attack"])
    save(fig, "u08-dp-sgd-step")


def dp_tradeoff():
    """Lesson 8.3: accuracy and membership leakage against the privacy parameter (Lab 8b)."""
    r = load("lab08-privacy")["results"]
    tags = ["s06", "s10", "s30"]
    eps = np.array([r[f"{t}_eps"] for t in tags])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
    ax = axes[0]
    ax.plot(eps, [r[f"{t}_acc_test"] for t in tags], "o-", color=COLORS["accent"], ms=5, label="DP-SGD")
    ax.axhline(r["s00_acc_test"], color=COLORS["gray"], ls="--", lw=1, label="same training, no noise")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel("Privacy parameter ϵ (δ = 1e-5)")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower right")
    ax.set_title("(a) utility", loc="left")
    ax = axes[1]
    grid = np.logspace(np.log10(eps.min() * 0.7), np.log10(eps.max() * 1.4), 200)
    ax.plot(grid, np.minimum(1, np.exp(grid) * 0.01 + r["dp_delta"]), color=COLORS["attack"], lw=1.2,
            label="ceiling from DP")
    tpr = np.array([r[f"{t}_cal_tpr_1"] for t in tags])
    lo = np.array([r[f"{t}_cal_tpr_1_lo"] for t in tags])
    hi = np.array([r[f"{t}_cal_tpr_1_hi"] for t in tags])
    ax.errorbar(eps, tpr, yerr=[tpr - lo, hi - tpr], fmt="o", color=COLORS["accent"], ms=5, capsize=3, lw=1,
                label="calibrated attack, 95% interval")
    ax.axhline(r["s00_cal_tpr_1"], color=COLORS["gray"], ls="--", lw=1, label="no noise")
    ax.axhline(0.01, color=COLORS["gray"], ls=":", lw=1, label="chance")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.5)
    ax.set_xlabel("Privacy parameter ϵ (δ = 1e-5)")
    ax.set_ylabel("TPR at 1% FPR")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7.5)
    ax.set_title("(b) membership leakage", loc="left")
    fig.tight_layout()
    save(fig, "u08-dp-tradeoff")


if __name__ == "__main__":
    poisoning_entry()
    privacy_attacks()
    smoothing_radius()
    dp_sgd_step()
    label_flipping()
    backdoor()
    filter_recall()
    mia_roc()
    robustness_curves()
    dp_tradeoff()

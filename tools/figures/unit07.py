"""Figures for Unit 7."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from figstyle import COLORS, WIDTH, save

RESULTS = Path(__file__).resolve().parent.parent.parent / "labs" / "results"


def load(lab):
    return json.loads((RESULTS / f"{lab}.json").read_text())["data"]


# MITRE ATLAS tactics in matrix order, content release 2026.09 (dated 15 September 2026),
# from the ATLAS data file https://atlas.mitre.org/atlas-data/dist/v6/ATLAS-2026.09.yaml.
ATLAS_TACTICS = [
    ("AML.TA0002", "Reconnaissance"),
    ("AML.TA0003", "Resource Development"),
    ("AML.TA0001", "AI Attack Adaptation"),
    ("AML.TA0004", "Initial Access"),
    ("AML.TA0000", "AI Model Access"),
    ("AML.TA0005", "Execution"),
    ("AML.TA0006", "Persistence"),
    ("AML.TA0012", "Privilege Escalation"),
    ("AML.TA0007", "Defense Evasion"),
    ("AML.TA0013", "Credential Access"),
    ("AML.TA0008", "Discovery"),
    ("AML.TA0015", "Lateral Movement"),
    ("AML.TA0009", "Collection"),
    ("AML.TA0014", "Command and Control"),
    ("AML.TA0010", "Exfiltration"),
    ("AML.TA0011", "Impact"),
]
# The evasion-relevant techniques used in this unit and the tactics each achieves.
ATLAS_TECHNIQUES = {
    "AML.T0015 Evade AI Model": ["AML.TA0004", "AML.TA0007", "AML.TA0011"],
    "AML.T0043 Craft Adversarial Data": ["AML.TA0001"],
    "AML.T0005 Create Proxy AI Model": ["AML.TA0001"],
    "AML.T0040 AI Model Inference API Access": ["AML.TA0000"],
    "AML.T0044 Full AI Model Access": ["AML.TA0000"],
}


# ------------------------------------------------------------------ Lesson 7.1

def threat_dimensions():
    """The three axes of a machine-learning threat model: goal, knowledge, capability."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.8))
    panels = [
        ("Goal", ["integrity", "availability", "privacy", "", "targeted vs", "indiscriminate"], COLORS["attack"]),
        ("Knowledge", ["white-box", "(full)", "gray-box", "(partial)", "black-box", "(query only)"], COLORS["normal"]),
        ("Capability", ["train time vs", "test time", "", "feature space vs", "problem space", ""], COLORS["green"]),
    ]
    for ax, (title, items, color) in zip(axes, panels):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(Rectangle((0.06, 0.08), 0.88, 0.84, fc="#F4F6F8", ec=color, lw=1.6))
        ax.text(0.5, 0.82, title, ha="center", fontsize=10, color=color)
        y = 0.68
        for it in items:
            ax.text(0.5, y, it, ha="center", va="center", fontsize=8, color=COLORS["accent"])
            y -= 0.104
    fig.text(0.5, 0.005, "a complete threat model specifies all three", ha="center", fontsize=8.5, color=COLORS["gray"])
    save(fig, "u07-threat-dimensions")


def atlas_tactics():
    """The ATLAS tactic sequence with the evasion techniques of this unit marked."""
    fig, ax = plt.subplots(figsize=(WIDTH, 4.2))
    n = len(ATLAS_TACTICS)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, n + 0.5)
    ax.axis("off")
    marked = set()
    for tech, tacs in ATLAS_TECHNIQUES.items():
        marked.update(tacs)
    for i, (tid, name) in enumerate(ATLAS_TACTICS):
        y = n - i - 1
        hit = tid in marked
        fc = "#DCE6F0" if hit else COLORS["light"]
        ax.add_patch(Rectangle((0.2, y + 0.1), 3.9, 0.8, fc=fc, ec=COLORS["gray"], lw=0.8))
        ax.text(0.35, y + 0.5, name, va="center", fontsize=7.6,
                color=COLORS["accent"], fontweight="normal")
        ax.text(4.0, y + 0.5, tid.replace("AML.", ""), va="center", ha="right", fontsize=6, color=COLORS["gray"])
    # map techniques to the tactics they achieve
    tac_y = {tid: n - i - 1 + 0.5 for i, (tid, _) in enumerate(ATLAS_TACTICS)}
    palette = [COLORS["attack"], COLORS["normal"], COLORS["green"], COLORS["gold"], COLORS["purple"]]
    tx = 6.3
    for k, (tech, tacs) in enumerate(ATLAS_TECHNIQUES.items()):
        ty = n - 1 - k * 1.1
        c = palette[k % len(palette)]
        ax.text(tx, ty + 0.5, tech, va="center", fontsize=6.8, color=c)
        for tid in tacs:
            ax.annotate("", xy=(4.15, tac_y[tid]), xytext=(tx - 0.1, ty + 0.5),
                        arrowprops=dict(arrowstyle="->", color=c, lw=0.9, alpha=0.8,
                                        connectionstyle="arc3,rad=-0.15"))
    ax.text(2.15, n + 0.1, "ATLAS tactics (release 2026.09)", ha="center", fontsize=8.5, color=COLORS["accent"])
    ax.text(tx + 0.9, n + 0.1, "techniques used in this unit", ha="center", fontsize=8.5, color=COLORS["accent"])
    save(fig, "u07-atlas-tactics")


def transfer_surrogate():
    """Transferability: craft on a substitute model, then apply to the unseen target."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    def box(x, y, w, h, text, color, fc="white"):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=color, lw=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=COLORS["accent"])

    box(0.3, 2.5, 2.6, 1.1, "query the target\nmodel for labels\n(black-box)", COLORS["normal"])
    box(0.3, 0.6, 2.6, 1.0, "train a substitute\n(surrogate) model", COLORS["green"])
    box(3.7, 0.6, 2.7, 1.0, "craft adversarial\nexamples on the\nsubstitute (white-box)", COLORS["green"])
    box(7.1, 1.5, 2.6, 1.1, "apply them to\nthe same target\n(black-box)", COLORS["attack"])
    ax.annotate("", xy=(1.6, 1.65), xytext=(1.6, 2.45), arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=1.3))
    ax.text(1.75, 2.05, "labels", fontsize=7, color=COLORS["gray"])
    ax.annotate("", xy=(3.65, 1.1), xytext=(2.95, 1.1), arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=1.3))
    ax.annotate("", xy=(7.05, 1.9), xytext=(6.45, 1.3), arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=1.3))
    ax.text(5.0, 0.1, "the substitute is trained, not copied; transfer works when it is close enough",
            ha="center", fontsize=7.5, color=COLORS["gray"])
    save(fig, "u07-transfer-surrogate")


# ------------------------------------------------------------------ Lesson 7.2

def fgsm_worked():
    """The worked FGSM example: one sign step lowers the logit by eps times the L1 norm of w."""
    z = np.linspace(-3, 3, 400)
    p = 1 / (1 + np.exp(-z))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.plot(z, p, color=COLORS["accent"], lw=1.6)
    ax.axhline(0.5, ls=":", color=COLORS["gray"], lw=1)
    ax.axvline(0.0, ls=":", color=COLORS["gray"], lw=1)
    ax.plot([0.8], [0.690], "o", color=COLORS["normal"], ms=8)
    ax.plot([0.5], [0.622], "o", color=COLORS["attack"], ms=8)
    ax.annotate("clean  x = (0.5, 0.2)\nz = 0.80, p = 0.690", (0.8, 0.690),
                xytext=(1.3, 0.30), fontsize=8, color=COLORS["normal"],
                arrowprops=dict(arrowstyle="-", color=COLORS["normal"], lw=0.8))
    ax.annotate("adversarial  x = (0.4, 0.3)\nz = 0.50, p = 0.622", (0.5, 0.622),
                xytext=(-2.95, 0.80), fontsize=8, color=COLORS["attack"],
                arrowprops=dict(arrowstyle="-", color=COLORS["attack"], lw=0.8))
    ax.annotate("", xy=(0.5, 0.645), xytext=(0.8, 0.712),
                arrowprops=dict(arrowstyle="->", color=COLORS["attack"], lw=1.4))
    ax.text(-2.95, 0.585, "FGSM step lowers the logit by\neps times ||w||_1 = 0.1 x 3 = 0.3",
            ha="left", fontsize=8, color=COLORS["attack"])
    ax.set_xlabel("Logit z = w . x")
    ax.set_ylabel("Predicted probability p of class 1")
    ax.set_ylim(0, 1.02)
    save(fig, "u07-fgsm-worked")


def linf_ball():
    """The L-infinity ball with one FGSM step at a corner and a PGD path with projection."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    eps = 1.0
    ax.set_xlim(-1.7, 3.1)
    ax.set_ylim(-1.5, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-eps, -eps), 2 * eps, 2 * eps, fc="#F0F3F6", ec=COLORS["accent"], lw=1.6))
    ax.text(0, -eps - 0.22, "L-infinity ball of radius eps around x", ha="center", fontsize=8, color=COLORS["accent"])
    ax.plot([0], [0], "o", color=COLORS["accent"], ms=7)
    ax.text(0.07, -0.18, "x", fontsize=9, color=COLORS["accent"])
    # gradient of the loss (points up and to the right); FGSM takes the sign step to a corner
    ax.annotate("", xy=(0.55, 0.42), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=1.2))
    ax.text(0.18, 0.5, "gradient of the loss", fontsize=7.5, color=COLORS["gray"])
    ax.plot([eps], [eps], "s", color=COLORS["normal"], ms=10)
    ax.annotate("FGSM: one sign step\nto corner (+eps, +eps)", (eps, eps), xytext=(1.35, 0.95),
                fontsize=8, color=COLORS["normal"], arrowprops=dict(arrowstyle="->", color=COLORS["normal"], lw=0.9))
    # PGD: random start, one in-ball step, a second that overshoots the top edge, then projection
    start = np.array([-0.75, 0.35])
    s1 = np.array([-0.20, 0.90])
    s2_raw = np.array([0.35, 1.45])      # leaves the ball through the top edge
    s2_proj = np.array([0.35, eps])      # projected onto the nearest point in the ball
    ax.plot(*start, "o", color=COLORS["attack"], ms=7, mfc="white", mec=COLORS["attack"])
    ax.text(start[0] - 0.05, start[1] - 0.22, "random start", fontsize=7.5, color=COLORS["attack"], ha="center")
    ax.annotate("", xy=s1, xytext=start, arrowprops=dict(arrowstyle="->", color=COLORS["attack"], lw=1.3))
    ax.annotate("", xy=s2_raw, xytext=s1, arrowprops=dict(arrowstyle="->", color=COLORS["attack"], lw=1.1, ls="--"))
    ax.plot(*s1, "o", color=COLORS["attack"], ms=4)
    ax.plot(*s2_raw, "x", color=COLORS["attack"], ms=8)
    ax.text(s2_raw[0] - 0.05, s2_raw[1] + 0.12, "step leaves the ball", fontsize=7.5,
            color=COLORS["attack"], ha="center")
    ax.annotate("", xy=s2_proj, xytext=s2_raw, arrowprops=dict(arrowstyle="->", color=COLORS["green"], lw=1.6))
    ax.plot(*s2_proj, "o", color=COLORS["green"], ms=6)
    ax.text(s2_proj[0] - 1.05, s2_proj[1] + 0.12, "projected onto\nthe boundary", fontsize=7.5,
            color=COLORS["green"], ha="center")
    ax.plot([], [], "-", color=COLORS["attack"], label="PGD path (step size alpha)")
    ax.legend(loc="lower right", fontsize=7.5, bbox_to_anchor=(1.0, 0.3))
    save(fig, "u07-linf-ball")


def robustness_curves():
    """Accuracy of the MNIST classifier under FGSM and PGD as the budget grows."""
    d = load("lab07-evasion-images")
    eps = d["eps"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.plot(eps, d["fgsm_curve"], "s--", color=COLORS["normal"], label="FGSM (one step)")
    ax.plot(eps, d["pgd_curve"], "o-", color=COLORS["attack"], label="PGD (10 steps, random start, 3 restarts)")
    ax.axhline(0.0, color=COLORS["gray"], lw=0.8)
    ax.set_xlabel("Perturbation budget eps (L-infinity, pixels in [0, 1])")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(-0.03, 1.0)
    ax.annotate("sanity check: a strong attack\ndrives accuracy toward zero", (0.3, d["pgd_curve"][eps.index(0.3)]),
                xytext=(0.17, 0.45), fontsize=8, color=COLORS["attack"],
                arrowprops=dict(arrowstyle="->", color=COLORS["attack"], lw=0.9))
    ax.legend(loc="upper right")
    save(fig, "u07-robustness-curves")


def adv_examples():
    """A few clean MNIST digits and their PGD adversarial versions, with predictions."""
    d = load("lab07-evasion-images")
    clean = np.array(d["example_clean"])
    adv = np.array(d["example_adv"])
    cp, ap, tl = d["clean_pred"], d["adv_pred"], d["true_labels"]
    k = min(5, len(clean))
    fig, axes = plt.subplots(2, k, figsize=(WIDTH, 3.0))
    for j in range(k):
        axes[0, j].imshow(clean[j], cmap="gray_r", vmin=0, vmax=1)
        axes[0, j].set_title(f"pred {cp[j]}", fontsize=8, color=COLORS["normal"])
        axes[0, j].axis("off")
        axes[1, j].imshow(adv[j], cmap="gray_r", vmin=0, vmax=1)
        axes[1, j].set_title(f"pred {ap[j]}", fontsize=8, color=COLORS["attack"])
        axes[1, j].axis("off")
    axes[0, 0].text(-0.3, 0.5, "clean", transform=axes[0, 0].transAxes, rotation=90,
                    va="center", fontsize=8.5, color=COLORS["normal"])
    axes[1, 0].text(-0.3, 0.5, "PGD eps=0.2", transform=axes[1, 0].transAxes, rotation=90,
                    va="center", fontsize=8.5, color=COLORS["attack"])
    save(fig, "u07-adv-examples")


# ------------------------------------------------------------------ Lesson 7.3

def masking_curves():
    """A proper evaluation reaches zero accuracy; a masked gradient leaves a false plateau."""
    eps = np.linspace(0, 0.5, 60)
    proper = np.clip(1.0 - 3.2 * eps, 0, 1)
    masked = 0.4 + 0.6 * np.exp(-5 * eps)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.plot(eps, proper, color=COLORS["attack"], label="strong adaptive attack")
    ax.plot(eps, masked, color=COLORS["normal"], ls="--", label="weak attack on a masked gradient")
    ax.axhline(0.0, color=COLORS["gray"], lw=0.8)
    ax.fill_between(eps, 0, masked, where=(eps > 0.3), color=COLORS["normal"], alpha=0.1)
    ax.annotate("plateau above zero at a large budget:\nsuspect gradient masking, not robustness",
                (0.42, masked[-5]), xytext=(0.30, 0.17), fontsize=8, color=COLORS["normal"],
                arrowprops=dict(arrowstyle="->", color=COLORS["normal"], lw=0.9))
    ax.set_xlabel("Perturbation budget eps")
    ax.set_ylabel("Reported accuracy under attack")
    ax.set_ylim(-0.03, 1.0)
    ax.legend(loc="upper right")
    save(fig, "u07-masking-curves")


def flows_evasion():
    """Evasion rate of the flow detector by family: unconstrained vs under problem-space constraints."""
    d = load("lab07-evasion-flows")
    fams = d["families"]
    unc = d["unconstrained_by_family"]
    con = d["constrained_by_family"]
    x = np.arange(len(fams))
    w = 0.38
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.bar(x - w / 2, unc, w, color=COLORS["attack"], label="unconstrained feature-space attack")
    ax.bar(x + w / 2, con, w, color=COLORS["green"], label="under problem-space constraints")
    for i in range(len(fams)):
        ax.text(x[i] - w / 2, unc[i] + 0.02, f"{unc[i]:.2f}", ha="center", fontsize=7)
        ax.text(x[i] + w / 2, con[i] + 0.02, f"{con[i]:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(fams)
    ax.set_ylabel("Evasion rate (share of detected attacks)")
    ax.set_xlabel("Attack family")
    ax.set_ylim(0, 1.32)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=8)
    save(fig, "u07-flows-evasion")


if __name__ == "__main__":
    threat_dimensions()
    atlas_tactics()
    transfer_surrogate()
    fgsm_worked()
    linf_ball()
    robustness_curves()
    adv_examples()
    masking_curves()
    flows_evasion()

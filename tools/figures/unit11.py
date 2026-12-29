"""Figures for Unit 11."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from figstyle import COLORS, WIDTH, save

RESULTS = Path(__file__).resolve().parents[2] / "labs" / "results"


def load(lab):
    return json.loads((RESULTS / f"{lab}.json").read_text(encoding="utf-8"))


def box(ax, x, y, w, h, text, ec, fontsize=8.5, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, zorder=3)


def arrow(ax, x0, y0, x1, y1, color=None, ls="-", connection="arc3"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color or COLORS["gray"], lw=1.1, ls=ls,
                                shrinkA=2, shrinkB=2, connectionstyle=connection), zorder=1)


def rmf_functions():
    """Lesson 11.1: the four functions of the NIST AI RMF core."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    ax.set_xlim(0, 10); ax.set_ylim(-0.05, 6.05); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Circle((5, 3), 3.0, fc="#EEF2F7", ec=COLORS["accent"], lw=1.4, zorder=0))
    ax.text(5, 5.62, "GOVERN", ha="center", fontsize=10, color=COLORS["accent"])
    ax.text(5, 5.54, "ownership, policies,\nroles, accountability", ha="center", va="top", fontsize=6.2,
            linespacing=1.1, color=COLORS["accent"])
    centers = {"MAP": (3.6, 2.2), "MEASURE": (6.4, 2.2), "MANAGE": (5.0, 3.85)}
    notes = {"MAP": "purpose, decision\nsupported, people\naffected, threats",
             "MEASURE": "error rates, base\nrate, per-group\nresults, robustness",
             "MANAGE": "thresholds,\nmonitoring, rollback,\nincident response"}
    for name, (x, y) in centers.items():
        ax.add_patch(Circle((x, y), 1.22, fc="white", ec=COLORS["normal"], lw=1.2, zorder=1))
        ax.text(x, y + 0.3, name, ha="center", va="center", fontsize=9, color=COLORS["normal"], zorder=2)
        ax.text(x, y - 0.38, notes[name], ha="center", va="center", fontsize=6.2, zorder=2)
    arrow(ax, 4.5, 1.25, 5.5, 1.25, connection="arc3,rad=0.4")
    arrow(ax, 7.45, 2.9, 6.2, 4.6, connection="arc3,rad=0.4")
    arrow(ax, 3.8, 4.6, 2.55, 2.9, connection="arc3,rad=0.4")
    save(fig, "u11-rmf-functions")


def eu_timeline():
    """Lesson 11.1: application dates of the EU AI Act, as amended in 2026."""
    original = [(date(2024, 8, 1), "Entry into force"), (date(2025, 2, 2), "Prohibitions,\nAI literacy"),
                (date(2025, 8, 2), "General-purpose\nAI models"), (date(2026, 8, 2), "General\napplication")]
    amended = [(date(2026, 7, 27), "2026 amendment\nin force"), (date(2026, 12, 2), "Added\nprohibitions"),
               (date(2027, 12, 2), "High-risk,\nAnnex III"), (date(2028, 8, 2), "High-risk,\nAnnex I")]
    moved = [(date(2026, 8, 2), date(2027, 12, 2)), (date(2027, 8, 2), date(2028, 8, 2))]
    x0 = date(2024, 6, 1)

    def x(d):
        return (d - x0).days / 365.25 + 2024 + 5 / 12

    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ax.axhline(0, color=COLORS["gray"], lw=1.2)
    levels_up = [0.55, 1.15, 0.55, 1.15]
    for (d, label), h in zip(original, levels_up):
        ax.plot([x(d), x(d)], [0, h], color=COLORS["normal"], lw=0.9)
        ax.plot(x(d), 0, "o", color=COLORS["normal"], ms=6)
        ax.text(x(d), h + 0.05, f"{label}\n{d.day} {d.strftime('%b')} {d.year}", ha="center", va="bottom", fontsize=7.3)
    levels_down = [-0.55, -1.2, -0.55, -1.2]
    for (d, label), h in zip(amended, levels_down):
        ax.plot([x(d), x(d)], [0, h], color=COLORS["attack"], lw=0.9)
        ax.plot(x(d), 0, "s", color=COLORS["attack"], ms=6)
        shift = -0.14 if label.startswith("2026 amendment") else 0.0  # clears the stem of the next date
        ax.text(x(d) + shift, h - 0.05, f"{label}\n{d.day} {d.strftime('%b')} {d.year}", ha="center", va="top", fontsize=7.3)
    ax.plot([x(date(2027, 8, 2))] * 2, [0, 0.75], color=COLORS["gray"], lw=0.8)
    ax.plot(x(date(2027, 8, 2)), 0, "o", mfc="white", mec=COLORS["normal"], ms=6)
    ax.text(x(date(2027, 8, 2)), 0.8, "High-risk, Annex I\n(original date)\n2 Aug 2027", ha="center", va="bottom",
            fontsize=7.3, color=COLORS["gray"])
    for a, b in moved:
        ax.annotate("", xy=(x(b), 0.05), xytext=(x(a), 0.05),
                    arrowprops=dict(arrowstyle="-|>", color=COLORS["gray"], lw=0.9, ls="--",
                                    connectionstyle="arc3,rad=-0.35"))
    for yr in range(2025, 2029):
        ax.text(x(date(yr, 1, 1)) + 0.02, -0.12, str(yr), ha="left", va="top", fontsize=7.5, color=COLORS["gray"])
        ax.plot([x(date(yr, 1, 1))] * 2, [-0.04, 0.04], color=COLORS["gray"], lw=0.8)
    ax.set_xlim(x(date(2024, 5, 1)), x(date(2028, 12, 1)))
    ax.set_ylim(-2.2, 2.2)
    ax.axis("off")
    save(fig, "u11-eu-timeline")


def precision_base_rate():
    """Lesson 11.2: equal error rates imply unequal precision when base rates differ."""
    tpr, fpr = 0.8, 0.01
    pi = np.linspace(0.002, 0.2, 400)
    prec = tpr * pi / (tpr * pi + fpr * (1 - pi))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.plot(100 * pi, prec, color=COLORS["accent"])
    for p, label, c in ((0.03, "group a, base rate 3%", COLORS["normal"]), (0.06, "group b, base rate 6%", COLORS["attack"])):
        v = tpr * p / (tpr * p + fpr * (1 - p))
        ax.plot(100 * p, v, "o", color=c, zorder=4)
        ax.annotate(f"{label}\nprecision {v:.3f}", (100 * p, v), xytext=(100 * p + 2.2, v - 0.18), fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=COLORS["gray"], lw=0.8))
    ax.set_xlabel("Base rate (% of cases that are positive)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 20)
    save(fig, "u11-precision-base-rate")


def audit_stages():
    """Lesson 11.3: the SMACTR internal audit stages with artifacts for a security detector."""
    stages = [("Scoping", "intended use,\nprinciples,\nuse-case review"),
              ("Mapping", "stakeholders,\nsystem map,\nfailure modes"),
              ("Artifact\ncollection", "audit checklist,\nmodel card,\ndatasheet"),
              ("Testing", "temporal and\nper-group tests,\nadaptive attacks"),
              ("Reflection", "risk analysis,\nremediation,\nmonitoring plan")]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    w = 1.6
    for k, (name, art) in enumerate(stages):
        x = 0.15 + k * 2.0
        box(ax, x, 1.85, w, 0.8, name, COLORS["accent"], fontsize=8.5)
        ax.text(x + w / 2, 1.55, art, ha="center", va="top", fontsize=7.2, color=COLORS["accent"])
        if k < len(stages) - 1:
            arrow(ax, x + w, 2.25, x + 2.0, 2.25)
    save(fig, "u11-audit-stages")


def site_rates():
    """Lesson 11.2: TPR and FPR per site under four threshold policies, from Lab 11."""
    pol = load("lab11-fairness-audit")["data"]["policies"]
    names = ["global", "equal FPR", "equal TPR", "equal FPR, chosen in advance"]
    labels = ["one global threshold", "equal FPR (retrospective)", "equal TPR (retrospective)", "equal FPR (chosen in advance)"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, key, scale, xlabel, title in ((axes[0], "tpr", 1, "True positive rate", "(a) True positive rate"),
                                          (axes[1], "fpr", 100, "False positive rate (%)", "(b) False positive rate")):
        for site, c, dy, mk in (("A", COLORS["normal"], 0.12, "o"), ("B", COLORS["attack"], -0.12, "s")):
            v = np.array([[r for r in pol[n] if r["site"] == site][0][key] for n in names]) * scale
            lo = np.array([[r for r in pol[n] if r["site"] == site][0][f"{key}_lo"] for n in names]) * scale
            hi = np.array([[r for r in pol[n] if r["site"] == site][0][f"{key}_hi"] for n in names]) * scale
            ax.errorbar(v, y + dy, xerr=[v - lo, hi - v], fmt=mk, color=c, ecolor=c, capsize=2.5, lw=1.1,
                        ms=4.5, label=f"site {site}")
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=9.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.62, 0.0), ncol=2, fontsize=8)
    fig.tight_layout()
    save(fig, "u11-site-rates")


def roc_sites():
    """Lesson 11.2: ROC curve per site with the operating points of three policies, from Lab 11."""
    d = load("lab11-fairness-audit")["data"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    markers = {"global": "o", "equal FPR": "s", "equal TPR": "^"}
    for site, c in (("A", COLORS["normal"]), ("B", COLORS["attack"])):
        r = d["roc"][site]
        f = np.array(r["fpr"]); t = np.array(r["tpr"])
        keep = f > 0
        ax.plot(100 * f[keep], t[keep], color=c, lw=1.4, label=f"site {site}")
        for name, mk in markers.items():
            row = [x for x in d["policies"][name] if x["site"] == site][0]
            ax.plot(100 * max(row["fpr"], 1e-3), row["tpr"], mk, color=c, mfc="white", mew=1.4, ms=7, zorder=4)
    for name, mk in markers.items():
        ax.plot([], [], mk, color=COLORS["gray"], mfc="white", mew=1.4, label=name)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 20)
    ax.set_ylim(0.2, 0.75)
    ax.set_xlabel("False positive rate (%, logarithmic)")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    save(fig, "u11-roc-sites")


def calibration_sites():
    """Lesson 11.3: reliability per site, from Lab 11."""
    cal = load("lab11-fairness-audit")["data"]["calibration"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    for site, c, mk in (("A", COLORS["normal"], "o"), ("B", COLORS["attack"], "s")):
        r = cal[site]
        ax.plot(r["mean_score"], r["fraction"], mk + "-", color=c, ms=5, label=f"site {site} (ECE {r['ece']:.3f})")
    ax.plot([0, 1], [0, 1], ":", color=COLORS["gray"], label="perfect calibration")
    ax.set_xlabel("Mean score in bin")
    ax.set_ylabel("Share of attacks in bin")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "u11-calibration-sites")


if __name__ == "__main__":
    rmf_functions()
    eu_timeline()
    precision_base_rate()
    audit_stages()
    if (RESULTS / "lab11-fairness-audit.json").exists():
        site_rates()
        roc_sites()
        calibration_sites()

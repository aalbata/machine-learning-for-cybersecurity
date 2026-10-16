"""Figures for Unit 2."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from figstyle import COLORS, WIDTH, save

ROOT = Path(__file__).resolve().parents[2]


def lab(name):
    return json.loads((ROOT / "labs" / "results" / f"{name}.json").read_text(encoding="utf-8"))


def _box(ax, x, y, w, h, text, color, fill="white", size=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=color, lw=1.2, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, zorder=3)


def _arrow(ax, x0, y0, x1, y1, color=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color or COLORS["gray"], lw=1.0), zorder=1)


def prep_order():
    """Which preparation steps come before and after the split (Lesson 2.1)."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    ax.set_xlim(0, 10.7)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    _box(ax, 0.05, 1.7, 1.45, 1.6, "Raw records\n(logs, flows,\nURLs)", COLORS["gray"], size=8)
    _box(ax, 1.9, 1.0, 2.75, 3.0, "Steps that learn nothing\n\nremove exact duplicates\nfix units, time zones\n"
         "drop impossible values\nlog(1 + x)", COLORS["accent"], fill="#EEF2F6", size=8)
    ax.text(3.27, 4.3, "may use all data", ha="center", fontsize=8.5, color=COLORS["accent"])
    _box(ax, 5.0, 1.95, 0.95, 1.1, "Split", COLORS["attack"], size=8.5)
    _arrow(ax, 1.5, 2.5, 1.9, 2.5)
    _arrow(ax, 4.65, 2.5, 5.0, 2.5)
    _box(ax, 6.3, 2.85, 4.3, 2.2, "Learned steps, fitted on training only\n\nimputation values, encoders,\n"
         "target statistics, scalers,\nTF-IDF vocabulary and weights,\nthe model",
         COLORS["normal"], fill="#EEF3F9", size=8)
    _box(ax, 6.45, 0.1, 4.05, 1.75, "Validation and test sets\n\napply the fitted steps unchanged,\n"
         "never refit on them", COLORS["gray"], size=8)
    _arrow(ax, 5.95, 2.7, 6.45, 3.7)
    _arrow(ax, 5.95, 2.3, 6.45, 1.1)
    _arrow(ax, 8.47, 2.85, 8.47, 1.85, COLORS["normal"])
    ax.text(8.6, 2.35, "fitted parameters", fontsize=8, color=COLORS["normal"], va="center")
    save(fig, "u02-prep-order")


def target_encoding():
    """Test AP with a target-encoded noise identifier (Lab 2)."""
    d = lab("lab02-leakage")["data"]["te_ap"]
    names = [("none", "no identifier"), ("naive", "naive encoding,\ntraining rows"),
             ("cross-fitted", "cross-fitted\nencoding"), ("naive on all days", "naive encoding\nbefore the split")]
    means = [np.mean(d[k]) for k, _ in names]
    sds = [np.std(d[k]) for k, _ in names]
    colors = [COLORS["gray"], COLORS["attack"], COLORS["normal"], COLORS["gold"]]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=sds, color=colors, width=0.6, capsize=3, error_kw=dict(lw=0.9))
    for xi, m in zip(x, means):
        ax.text(xi, m + 0.03, f"{m:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [n for _, n in names])
    ax.set_ylabel("Average precision on test days")
    ax.set_ylim(0, 0.85)
    ax.grid(axis="x", visible=False)
    save(fig, "u02-target-encoding")


def log_transform():
    """Distribution of src_bytes before and after log(1 + x) (Lesson 2.1)."""
    df = pd.read_csv(ROOT / "data" / "flows.csv").drop_duplicates()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    for ax, transform, label in [(axes[0], lambda v: v, "src_bytes (bytes)"),
                                 (axes[1], np.log1p, "log(1 + src_bytes)")]:
        values = transform(df["src_bytes"].to_numpy(dtype=float))
        bins = np.linspace(values.min(), values.max(), 41)
        for lab_, color, name, ls in [(0, COLORS["normal"], "normal", "-"), (1, COLORS["attack"], "attack", "--")]:
            v = values[df["label"].to_numpy() == lab_]
            h, edges = np.histogram(v, bins=bins)
            ax.step(edges[:-1], h / h.sum(), where="post", color=color, ls=ls, label=name)
        ax.set_xlabel(label)
    axes[0].set_ylabel("Share of records in class")
    axes[0].ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    axes[1].legend(loc="upper right")
    axes[0].set_title("(a) raw", loc="left")
    axes[1].set_title("(b) after log transform", loc="left")
    fig.tight_layout()
    save(fig, "u02-log-transform")


def split_schemes():
    """Random, grouped and temporal splits as host-by-day grids (Lesson 2.2)."""
    rng = np.random.default_rng(3)
    hosts, days = 20, 14
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.9), sharey=True)
    test_hosts = set(rng.choice(hosts, 6, replace=False))
    for k, (ax, title) in enumerate(zip(axes, ["(a) random", "(b) grouped by host", "(c) temporal"])):
        for h in range(hosts):
            for d in range(days):
                if k == 0:
                    share = rng.uniform(0.15, 0.45)
                    ax.add_patch(Rectangle((d, h), 1, 1, fc=COLORS["normal"], ec="white", lw=0.6))
                    ax.add_patch(Rectangle((d, h), share, 1, fc=COLORS["gold"], ec="none"))
                else:
                    test = (h in test_hosts) if k == 1 else (d >= 10)
                    ax.add_patch(Rectangle((d, h), 1, 1, fc=COLORS["gold"] if test else COLORS["normal"], ec="white", lw=0.6))
        ax.set_xlim(0, days)
        ax.set_ylim(0, hosts)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Day")
        ax.set_xticks([0.5, 9.5, 13.5], ["0", "9", "13"])
        ax.grid(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks([0.5, 19.5], ["host 1", "host 20"])
    handles = [Rectangle((0, 0), 1, 1, fc=COLORS["normal"]), Rectangle((0, 0), 1, 1, fc=COLORS["gold"])]
    fig.legend(handles, ["training", "test"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "u02-split-schemes")


def split_ap():
    """AP under each evaluation (Lab 2)."""
    res = lab("lab02-leakage")
    t = res["data"]["ap_table"]
    leak = res["data"]["leak"]
    rows = [("random|", "random,\nraw"), ("random_dedup", "random,\ndeduplicated"), ("grouped", "grouped\nby host"),
            ("temporal", "temporal"), ("leak", "temporal with\nticket_opened")]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1))
    x = np.arange(len(rows))
    for j, (kind, color, name, hatch) in enumerate([("hgb", COLORS["normal"], "gradient boosting", ""),
                                                    ("lr", COLORS["gold"], "logistic regression", "///")]):
        m, s = [], []
        for key, _ in rows:
            if key == "leak":
                v = leak[kind]
            elif key == "random|":
                v = t[f"random_raw|{kind}"]
            else:
                v = t[f"{key}|{kind}"]
            m.append(v[0])
            s.append(v[1])
        ax.bar(x + (j - 0.5) * 0.36, m, 0.34, yerr=s, color=color, hatch=hatch, edgecolor="white", lw=0,
               capsize=2.5, error_kw=dict(lw=0.9), label=name)
    base = res["results"]["prevalence_test"]
    ax.axhline(base, ls=":", color=COLORS["gray"], lw=1, label="base rate of the temporal test days")
    ax.set_xticks(x, [r[1] for r in rows])
    ax.set_ylabel("Average precision")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.15), fontsize=8)
    save(fig, "u02-split-ap")


def nested_cv():
    """Nested cross-validation schematic (Lesson 2.2)."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    ax.set_xlim(-1.9, 12.2)
    ax.set_ylim(-3.3, 5.4)
    ax.axis("off")
    K, w = 5, 1.6
    for r in range(K):
        y = 4.6 - r * 0.9
        ax.text(-0.15, y + 0.27, f"outer fold {r + 1}", ha="right", va="center", fontsize=8)
        for c in range(K):
            ax.add_patch(Rectangle((c * w, y), w - 0.08, 0.55, fc=COLORS["gold"] if c == r else COLORS["normal"], ec="white"))
    ax.add_patch(Rectangle((w - 0.06, 4.5), 4 * w, 0.75, fc="none", ec=COLORS["accent"], lw=1.2, ls="--"))
    ax.text(8.3, 4.87, "dashed: training part of fold 1;\nits gold test fold is scored\nonce at the end", fontsize=8, va="center", color=COLORS["accent"])
    ax.text(w - 0.06, -0.15, "inner 3-fold cross-validation inside the dashed block (outer fold 1)", fontsize=8,
            color=COLORS["accent"], va="center")
    inner_w = 4 * w / 3
    for r in range(3):
        y = -0.95 - r * 0.75
        for c in range(3):
            ax.add_patch(Rectangle((w - 0.06 + c * inner_w, y), inner_w - 0.08, 0.5,
                                   fc=COLORS["green"] if c == r else COLORS["light"], ec="white"))
    ax.text(8.3, -1.7, "each candidate\nhyperparameter is trained\non gray, scored on green;\nthe best is refitted on\n"
            "the whole dashed block", fontsize=8, va="center", color=COLORS["accent"])
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in (COLORS["normal"], COLORS["gold"], COLORS["light"], COLORS["green"])]
    ax.legend(handles, ["outer training part", "outer test fold", "inner training", "inner validation"],
              loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=8)
    save(fig, "u02-nested-cv")


def worked_curves():
    """ROC and precision-recall curves of the eight-record example (Lesson 2.3)."""
    scores = np.array([0.92, 0.81, 0.74, 0.60, 0.55, 0.43, 0.30, 0.12])
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    P, N = y.sum(), (1 - y).sum()
    tp = np.concatenate([[0], np.cumsum(y)])
    fp = np.concatenate([[0], np.cumsum(1 - y)])
    tpr, fpr = tp / P, fp / N
    prec = tp[1:] / np.arange(1, len(y) + 1)
    rec = tpr[1:]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
    ax = axes[0]
    ax.fill_between(fpr, tpr, step=None, color=COLORS["light"], alpha=0.7, lw=0)
    ax.plot(fpr, tpr, "-o", color=COLORS["accent"], ms=4)
    ax.plot([0, 1], [0, 1], ":", color=COLORS["gray"])
    ax.text(0.55, 0.3, "AUC = 11/15\n$\\approx$ 0.733", fontsize=9)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("(a) ROC curve", loc="left")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax = axes[1]
    # Step function used by AP: precision at each attack holds until the next recall level.
    r_steps = [0] + [rec[i] for i in range(len(y)) if y[i] == 1]
    p_steps = [prec[i] for i in range(len(y)) if y[i] == 1]
    for k in range(len(p_steps)):
        ax.plot([r_steps[k], r_steps[k + 1]], [p_steps[k], p_steps[k]], color=COLORS["accent"], lw=1.8,
                label="step function of AP" if k == 0 else None)
        ax.plot([r_steps[k + 1], r_steps[k + 1]], [p_steps[k], p_steps[k + 1] if k + 1 < len(p_steps) else p_steps[k]],
                color=COLORS["accent"], lw=1.8)
    ax.plot(np.r_[0, rec], np.r_[1, prec], "--o", color=COLORS["gray"], ms=3.5, lw=1, label="points joined linearly")
    ax.axhline(P / (P + N), ls=":", color=COLORS["gray"])
    ax.text(0.02, P / (P + N) - 0.07, "base rate 0.375", fontsize=8, color=COLORS["gray"])
    ax.text(0.05, 0.12, "AP = 0.722", fontsize=9)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("(b) precision-recall curve", loc="left")
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "u02-worked-curves")


def temporal_curves():
    """ROC and PR curves of the temporal split (Lab 2)."""
    res = lab("lab02-leakage")
    d, r = res["data"], res["results"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.7))
    styles = {"hgb": (COLORS["normal"], "-", "gradient boosting"), "lr": (COLORS["gold"], "--", "logistic regression")}
    for kind, (color, ls, name) in styles.items():
        axes[0].plot(d[f"roc_{kind}"]["fpr"], d[f"roc_{kind}"]["tpr"], ls=ls, color=color,
                     label=f"{name}, AUC {r['auc_' + kind]:.3f}")
        axes[1].step(d[f"pr_{kind}"]["recall"], d[f"pr_{kind}"]["precision"], where="post", ls=ls, color=color,
                     label=f"{name}, AP {r['ap_' + kind]:.3f}")
    axes[0].plot([0, 1], [0, 1], ":", color=COLORS["gray"])
    axes[1].axhline(r["prevalence_test"], ls=":", color=COLORS["gray"])
    bp = d["budget_point"]
    axes[0].plot([bp["fpr"]], [bp["tpr"]], "o", color=COLORS["attack"], ms=6, zorder=5)
    axes[1].plot([bp["tpr"]], [bp["precision"]], "o", color=COLORS["attack"], ms=6, zorder=5,
                 label="20 alerts per day")
    axes[0].annotate("20 alerts\nper day", (bp["fpr"], bp["tpr"]), xytext=(0.1, 0.36), fontsize=8,
                     arrowprops=dict(arrowstyle="-", color=COLORS["gray"], lw=0.8))
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate (recall)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[0].set_title("(a) ROC", loc="left")
    axes[1].set_title("(b) precision-recall", loc="left")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.8)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.8)
    axes[1].set_ylim(0, 1.05)
    fig.tight_layout()
    save(fig, "u02-temporal-curves")


def pr_base_rate():
    """PR curves of one detector at three base rates, by reweighting normal records (Lab 2)."""
    curves = lab("lab02-leakage")["data"]["pr_hgb_at"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1))
    for c, ls, color in zip(curves, ["-", "--", "-."], [COLORS["normal"], COLORS["gold"], COLORS["attack"]]):
        ax.step(c["recall"], c["precision"], where="post", ls=ls, color=color, label=f"base rate {c['base_rate']:.1%}")
        ax.axhline(c["base_rate"], ls=":", color=color, lw=0.9)
    ax.plot([], [], ":", color=COLORS["gray"], lw=0.9, label="random baselines (dotted)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    save(fig, "u02-pr-base-rate")


def calibration():
    """Reliability diagrams (Lab 2)."""
    d = lab("lab02-leakage")["data"]["calibration"]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 3.6))
    styles = {"plain": (COLORS["gray"], "o", "-"), "balanced": (COLORS["attack"], "s", "--"),
              "balanced + Platt": (COLORS["normal"], "^", "-."), "balanced + isotonic": (COLORS["green"], "D", ":")}
    for name, (color, marker, ls) in styles.items():
        c = d[name]
        sizes = 8 + 60 * np.sqrt(np.array(c["counts"]) / max(c["counts"]))
        ax.plot(c["mean_pred"], c["frac_pos"], ls=ls, color=color, lw=1.2, label=name)
        ax.scatter(c["mean_pred"], c["frac_pos"], s=sizes, color=color, marker=marker, zorder=3, edgecolors="white", lw=0.5)
    ax.plot([0, 1], [0, 1], ":", color=COLORS["gray"], lw=1)
    ax.set_xlabel("Mean predicted probability in bin")
    ax.set_ylabel("Share of attacks in bin")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "u02-calibration")


if __name__ == "__main__":
    prep_order()
    target_encoding()
    log_transform()
    split_schemes()
    split_ap()
    nested_cv()
    worked_curves()
    temporal_curves()
    pr_base_rate()
    calibration()

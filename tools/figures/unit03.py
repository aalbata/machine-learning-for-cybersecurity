"""Figures for Unit 3."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from figstyle import COLORS, WIDTH, save

ROOT = Path(__file__).resolve().parents[2]


def lab(name):
    return json.loads((ROOT / "labs" / "results" / f"{name}.json").read_text(encoding="utf-8"))


def ols_worked():
    """Least-squares line of the seven-site log-volume example (Lesson 3.1)."""
    from scipy import stats
    x = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0])
    y = np.array([62.0, 72.0, 85.0, 95.0, 108.0, 119.0, 130.0])
    n = len(x)
    xb, yb = x.mean(), y.mean()
    sxx = np.sum((x - xb) ** 2)
    w = np.sum((x - xb) * (y - yb)) / sxx
    b = yb - w * xb
    s = np.sqrt(np.sum((y - b - w * x) ** 2) / (n - 2))
    x0 = 15.0
    y0 = b + w * x0
    half = stats.t.ppf(0.975, n - 2) * s * np.sqrt(1 + 1 / n + (x0 - xb) ** 2 / sxx)
    print(f"ols: w={w:.4f} b={b:.4f} yhat(15)={y0:.2f} PI=({y0 - half:.2f}, {y0 + half:.2f})")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.2))
    ax.axvspan(13, 16, color=COLORS["light"], alpha=0.45, lw=0, zorder=0)
    ax.text(14.5, 57, "beyond the\nobserved sites", ha="center", va="bottom", fontsize=8, color=COLORS["gray"])
    xs = np.array([1.0, 13.0])
    ax.plot(xs, b + w * xs, "-", color=COLORS["accent"], lw=1.4, label="fitted line, observed range")
    xe = np.array([13.0, 15.0])
    ax.plot(xe, b + w * xe, "--", color=COLORS["accent"], lw=1.4, label="extrapolated to 15")
    ax.scatter(x, y, s=24, color=COLORS["accent"], zorder=3, label="sites")
    ax.plot([xb], [yb], "D", ms=8, mfc="white", mec=COLORS["gold"], mew=1.8, zorder=4,
            label=rf"mean point $(\bar{{x}}, \bar{{y}})$ = ({xb:.0f}, {yb:.2f})")
    ax.errorbar([x0], [y0], yerr=[[half], [half]], fmt="o", ms=6, mfc="white", mec=COLORS["purple"],
                ecolor=COLORS["purple"], mew=1.5, capsize=3, zorder=4,
                label="prediction at 15 with 95% prediction interval")
    ax.set_xlim(0, 16)
    ax.set_ylim(50, 160)
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax.set_xlabel("Monitored hosts at the site (hundreds)")
    ax.set_ylabel("Log volume (GB per day)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "u03-ols-worked")


def gradient_descent():
    """Gradient descent on the MSE of the four-point example (Lesson 3.1)."""
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([2.0, 3.0, 5.0, 6.0])
    X = np.c_[np.ones(4), x]

    def loss(b, w):
        return np.mean((y[:, None, None] - b - w * x[:, None, None]) ** 2, axis=0)

    B, W = np.meshgrid(np.linspace(-1.0, 2.0, 300), np.linspace(-0.2, 2.8, 300))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    cs = ax.contour(B, W, loss(B, W), levels=[0.06, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4], colors=COLORS["gray"], linewidths=0.7)
    ax.clabel(cs, levels=cs.levels[2:], fontsize=7, fmt="%.2g")
    for eta, ls, color in [(0.05, "-", COLORS["normal"]), (0.11, "--", COLORS["attack"])]:
        th = np.array([1.8, 0.4])
        path = [th.copy()]
        for _ in range(30):
            th = th - eta * (2 / 4) * X.T @ (X @ th - y)
            path.append(th.copy())
        p = np.array(path)
        ax.plot(p[:, 0], p[:, 1], ls=ls, color=color, marker="o", ms=2.5, lw=1.1, label=f"learning rate {eta}")
    ax.plot([0.5], [1.4], "x", color=COLORS["accent"], ms=9, mew=2, label="normal-equation solution")
    ax.set_xlabel("Intercept b")
    ax.set_ylabel("Slope w")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "u03-gradient-descent")


def sigmoid_logloss():
    """Sigmoid and per-record log-loss (Lesson 3.1)."""
    z = np.linspace(-6, 6, 400)
    s = 1 / (1 + np.exp(-z))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
    axes[0].plot(z, s, color=COLORS["accent"])
    axes[0].axhline(0.5, ls=":", color=COLORS["gray"], lw=0.9)
    axes[0].set_xlabel("Score z = w·x + b")
    axes[0].set_ylabel("σ(z), probability of attack")
    axes[0].set_title("(a) sigmoid", loc="left")
    axes[1].plot(z, -np.log(s), color=COLORS["attack"], label="attack (y = 1)")
    axes[1].plot(z, -np.log(1 - s), "--", color=COLORS["normal"], label="normal (y = 0)")
    axes[1].set_xlabel("Score z")
    axes[1].set_ylabel("Log-loss of one record")
    axes[1].set_title("(b) log-loss", loc="left")
    axes[1].legend(loc="upper center", fontsize=8)
    fig.tight_layout()
    save(fig, "u03-sigmoid-logloss")


def regularization_path():
    """L1 and L2 paths and AP against C (Lab 3a)."""
    p = lab("lab03-models")["data"]["path"]
    C = np.array(p["C"])
    feats = p["features"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0))
    cmap = plt.get_cmap("tab20")
    for ax, pen, title in [(axes[0], "l1", "(a) L1 coefficients"), (axes[1], "l2", "(b) L2 coefficients")]:
        coefs = np.array(p[pen])
        for j, f in enumerate(feats):
            ax.plot(C, coefs[:, j], lw=1, color=cmap(j % 20))
        ax.set_xscale("log")
        ax.set_xlabel("C")
        ax.set_title(title, loc="left")
        ax.axhline(0, color=COLORS["gray"], lw=0.6)
    axes[0].set_ylabel("Coefficient (log-odds per SD)")
    # Label the three largest final coefficients in panel (b).
    final = np.array(p["l2"])[-1]
    for j in np.argsort(-np.abs(final))[:3]:
        axes[1].annotate(feats[j], (C[-1], final[j]), xytext=(-4, 0), textcoords="offset points", ha="right",
                         va="center", fontsize=7)
    ax = axes[2]
    ax.plot(C, p["ap_l2"], "-", color=COLORS["normal"], label="L2, test")
    ax.plot(C, p["ap_train_l2"], "--", color=COLORS["normal"], label="L2, training")
    ax.plot(C, p["ap_l1"], "-", color=COLORS["gold"], label="L1, test")
    ax.plot(C, p["ap_train_l1"], "--", color=COLORS["gold"], label="L1, training")
    ax.set_xscale("log")
    ax.set_xlabel("C")
    ax.set_ylabel("Average precision")
    ax.set_title("(c) AP", loc="left")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "u03-regularization-path")


def distance_concentration():
    """Relative contrast of distances against dimension (Lesson 3.2)."""
    rng = np.random.default_rng(0)
    dims = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    med = []
    for d in dims:
        X = rng.random((1000, d))
        vals = []
        for _ in range(20):
            q = rng.random(d)
            dist = np.linalg.norm(X - q, axis=1)
            vals.append((dist.max() - dist.min()) / dist.min())
        med.append(np.median(vals))
    print("relative contrast medians:", dict(zip(dims, np.round(med, 3))))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.plot(dims, med, "o-", color=COLORS["accent"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Dimension")
    ax.set_ylabel("(D_max − D_min) / D_min")
    save(fig, "u03-distance-concentration")


def svm_margin():
    """A soft-margin linear SVM on synthetic 2D data (Lesson 3.2)."""
    from sklearn.svm import SVC
    rng = np.random.default_rng(4)
    a = rng.normal([0, 0], 0.6, size=(40, 2))
    b = rng.normal([2.2, 2.0], 0.6, size=(40, 2))
    X = np.vstack([a, b])
    y = np.r_[-np.ones(40), np.ones(40)]
    m = SVC(kernel="linear", C=1.0).fit(X, y)
    w, b0 = m.coef_[0], m.intercept_[0]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.7, 4.0))
    ax.scatter(a[:, 0], a[:, 1], s=16, color=COLORS["normal"], label="normal", zorder=3)
    ax.scatter(b[:, 0], b[:, 1], s=16, color=COLORS["attack"], marker="s", label="attack", zorder=3)
    sv = m.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=90, facecolors="none", edgecolors=COLORS["accent"], lw=1.0, label="support vectors", zorder=4)
    xs = np.linspace(-1.8, 4.0, 10)
    for c, ls in [(0, "-"), (1, "--"), (-1, "--")]:
        ax.plot(xs, (c - b0 - w[0] * xs) / w[1], ls=ls, color=COLORS["accent"], lw=1.2)
    ax.set_xlim(-1.8, 4.0)
    ax.set_ylim(-1.8, 4.0)
    ax.set_aspect("equal")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.plot([], [], " ", label=f"margin width 2/‖w‖ = {2 / np.linalg.norm(w):.2f}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8)
    save(fig, "u03-svm-margin")


def decision_boundaries():
    """Decision boundaries of four models on two features (Lab 3a)."""
    d = lab("lab03-models")["data"]["boundary"]
    g0, g1 = np.array(d["g0"]), np.array(d["g1"])
    G0, G1 = np.meshgrid(g0, g1)
    cmap = LinearSegmentedColormap.from_list("risk", [COLORS["normal"], "#F2F2F2", COLORS["attack"]])
    names = list(d["prob"].keys())
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.4), sharex=True, sharey=True)
    pts = d["points"]
    px, py, pl = np.array(pts["x"]), np.array(pts["y"]), np.array(pts["label"])
    for ax, name, letter in zip(axes.ravel(), names, "abcd"):
        cf = ax.contourf(G0, G1, np.array(d["prob"][name]), levels=np.linspace(0, 1, 11), cmap=cmap, rasterized=True)
        ax.scatter(px[pl == 0], py[pl == 0], s=4, c="white", edgecolors=COLORS["gray"], linewidths=0.3, rasterized=True)
        ax.scatter(px[pl == 1], py[pl == 1], s=5, c="black", rasterized=True)
        ax.set_title(f"({letter}) {name}", loc="left", fontsize=9)
        ax.grid(False)
    for ax in axes[1]:
        ax.set_xlabel("log(1 + count)")
    for ax in axes[:, 0]:
        ax.set_ylabel("serror_rate")
    fig.tight_layout()
    cbar = fig.colorbar(cf, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label("Predicted probability of attack")
    save(fig, "u03-decision-boundaries")


def url_ngrams():
    """Largest n-gram weights of the URL model (Lab 3b)."""
    d = lab("lab03-phishing-urls")["data"]
    phish, legit = d["top_phish"][:12], d["top_legit"][:12]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6))
    for ax, items, color, title in [(axes[0], phish, COLORS["attack"], "(a) toward phishing"),
                                    (axes[1], legit, COLORS["normal"], "(b) toward legitimate")]:
        labels = [f"'{n}'" for n, _ in items][::-1]
        vals = [v for _, v in items][::-1]
        ax.barh(range(len(vals)), vals, color=color, height=0.7)
        ax.set_yticks(range(len(vals)), labels, fontsize=8, family="monospace")
        ax.set_xlabel("Coefficient")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "u03-url-ngrams")


def tree_split():
    """The worked Gini/entropy split (Lesson 3.3)."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def node(x, y, n, a, title):
        w, h = 3.6, 1.7
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc="white", ec=COLORS["accent"], lw=1.1))
        p = a / n
        g = 2 * p * (1 - p)
        H = -sum(q * np.log2(q) for q in (p, 1 - p) if q > 0)
        ax.text(x, y + 0.5, title, ha="center", va="center", fontsize=8.5)
        ax.text(x, y + 0.08, f"{n} records, {a} attacks", ha="center", va="center", fontsize=8)
        ax.text(x, y - 0.3, f"Gini {g:.3f}, entropy {H:.3f} bits", ha="center", va="center", fontsize=8)
        bx, bw = x - 1.2, 2.4
        ax.add_patch(Rectangle((bx, y - 0.72), bw * p, 0.18, fc=COLORS["attack"], ec="none"))
        ax.add_patch(Rectangle((bx + bw * p, y - 0.72), bw * (1 - p), 0.18, fc=COLORS["normal"], ec="none"))

    node(5, 4.9, 100, 20, "parent node")
    node(2.0, 1.2, 75, 3, "serror_rate ≤ 0.5")
    node(8.0, 1.2, 25, 17, "serror_rate > 0.5")
    for xe in (2.0, 8.0):
        ax.annotate("", xy=(xe, 2.05), xytext=(5, 4.05), arrowprops=dict(arrowstyle="-|>", color=COLORS["gray"], lw=1))
    ax.text(5, 2.9, "decrease: Gini 0.154, entropy 0.314 bits\n(split on count > 40: 0.095 and 0.202 bits)",
            ha="center", va="center", fontsize=8, color=COLORS["accent"], zorder=3,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"))
    save(fig, "u03-tree-split")


def depth_sweep():
    """Train and test AP against tree depth (Lab 3a)."""
    d = lab("lab03-models")["data"]["depth"]
    labels = d["depths"][:-1] + ["none"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.plot(x, d["train"], "--o", ms=3, color=COLORS["gold"], label="training days")
    ax.plot(x, d["test"], "-o", ms=3, color=COLORS["normal"], label="test days")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlabel("Maximum depth of the tree")
    ax.set_ylabel("Average precision")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    save(fig, "u03-depth-sweep")


def model_comparison():
    """AP and recall at 100 alerts per day for seven classifiers (Lab 3a)."""
    res = lab("lab03-models")
    models = res["data"]["models"]
    short = {"logistic regression": "logistic\nregression", "k-nearest neighbors": "k-NN",
             "SVM (RBF kernel)": "SVM\n(RBF)", "Gaussian naive Bayes": "Gaussian\nnaive Bayes",
             "decision tree": "decision\ntree", "random forest": "random\nforest", "gradient boosting": "gradient\nboosting"}
    names = [short[m["name"]] for m in models]
    y = np.arange(len(models))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    ap = np.array([m["ap"] for m in models])
    lo = np.array([m["boot"][0] for m in models])
    hi = np.array([m["boot"][1] for m in models])
    ax.barh(y, ap, color=COLORS["normal"], height=0.6)
    ax.hlines(y, lo, hi, color="black", lw=1.2)
    base = res["results"]["n_test_attacks"] / res["results"]["n_test"]
    ax.axvline(base, ls=":", color=COLORS["gray"])
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Average precision, test days")
    ax.set_title("(a) AP with 95% bootstrap interval", loc="left", fontsize=9)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    r = np.array([m["recall100"] for m in models])
    ax.plot(r, y, "D", color=COLORS["attack"], ms=6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Recall at 100 alerts per day")
    ax.set_title("(b) recall within budget", loc="left", fontsize=9)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "u03-model-comparison")


def importance():
    """Permutation importance and the noise-column comparison (Lab 3a)."""
    d = lab("lab03-models")["data"]
    perm = d["perm"]
    nc = d["noise_compare"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    f = perm["features"][::-1]
    m = np.array(perm["mean"][::-1])
    s = np.array(perm["sd"][::-1])
    ax.barh(range(len(f)), m, xerr=s, color=COLORS["normal"], height=0.65, error_kw=dict(lw=0.8))
    ax.set_yticks(range(len(f)), f, fontsize=7.5)
    ax.set_xlabel("Drop in test AP when shuffled")
    ax.set_title("(a) permutation importance", loc="left", fontsize=9)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    feats = nc["features"][:14]
    imp = np.array(nc["impurity"][:14])
    pm = np.array(nc["permutation"][:14])
    yy = np.arange(len(feats))[::-1]
    ax.barh(yy + 0.18, imp, height=0.36, color=COLORS["gold"], label="impurity (training)")
    ax.barh(yy - 0.18, pm, height=0.36, color=COLORS["normal"], label="permutation (test AP)")
    labels = [("noise  ◄" if n == "noise" else n) for n in feats]
    ax.set_yticks(yy, labels, fontsize=7.5)
    for t, n in zip(ax.get_yticklabels(), feats):
        if n == "noise":
            t.set_color(COLORS["attack"])
    ax.set_xlabel("Importance")
    ax.set_title("(b) forest with a noise column", loc="left", fontsize=9)
    ax.legend(loc="center right", fontsize=7.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "u03-importance")


if __name__ == "__main__":
    ols_worked()
    gradient_descent()
    sigmoid_logloss()
    regularization_path()
    distance_concentration()
    svm_margin()
    decision_boundaries()
    url_ngrams()
    tree_split()
    depth_sweep()
    model_comparison()
    importance()

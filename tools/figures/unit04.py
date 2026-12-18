"""Figures for Unit 4."""

import json
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from figstyle import COLORS, ROOT, WIDTH, save

LAB = ROOT / "labs" / "results" / "lab04-anomaly.json"


def lab():
    return json.loads(LAB.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Lesson 4.1

def kmeans_steps():
    """The worked k-means example of Lesson 4.1: six points, two clusters, Lloyd's iterations."""
    X = np.array([[1, 1], [1, 2], [2, 1], [4, 3], [5, 4], [4, 4]], float)
    mu = np.array([[1, 1], [2, 1]], float)
    states = []
    for _ in range(3):
        d = ((X[:, None, :] - mu[None]) ** 2).sum(-1)
        a = d.argmin(1)
        states.append((mu.copy(), a.copy()))
        mu = np.array([X[a == k].mean(0) for k in range(2)])
    cols = [COLORS["normal"], COLORS["gold"]]
    titles = ["(a) start", "(b) after one update", "(c) converged"]
    objectives = []
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.7), sharey=True)
    for ax, (m, a), title in zip(axes, states, titles):
        J = sum(((X[i] - m[a[i]]) ** 2).sum() for i in range(len(X)))
        objectives.append(J)
        for i, p in enumerate(X):
            ax.plot([p[0], m[a[i], 0]], [p[1], m[a[i], 1]], color=cols[a[i]], lw=0.8, alpha=0.6, zorder=1)
            ax.scatter(*p, s=36, color=cols[a[i]], zorder=3, edgecolor="white", linewidth=0.6)
        for k in range(2):
            ax.scatter(*m[k], marker="X", s=110, color=cols[k], edgecolor=COLORS["accent"], linewidth=0.8, zorder=4)
        ax.set_title(title, fontsize=9)
        label = f"{J:g}" if abs(J * 16 - round(J * 16)) < 1e-9 else f"{J:.4g}"
        ax.text(0.04, 0.96, f"J = {label}", transform=ax.transAxes, va="top", fontsize=9)
        ax.set_xlim(0.3, 5.7)
        ax.set_ylim(0.3, 4.9)
        ax.set_aspect("equal")
        ax.set_xlabel("feature 1")
    axes[0].set_ylabel("feature 2")
    handles = [Line2D([], [], marker="o", ls="", color=cols[0], label="cluster 1"),
               Line2D([], [], marker="o", ls="", color=cols[1], label="cluster 2"),
               Line2D([], [], marker="X", ls="", color=COLORS["gray"], markeredgecolor=COLORS["accent"], label="center")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(bottom=0.25)
    save(fig, "u04-kmeans-steps")
    return objectives


def silhouette_k():
    """Inertia and mean silhouette of k-means on the training period of Lab 4."""
    d = lab()["data"]
    ks, inertia, sil = d["ks"], d["inertia"], d["silhouette"]
    best = ks[int(np.argmax(sil))]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
    axes[0].plot(ks, np.array(inertia) / 1000, "o-", color=COLORS["accent"], ms=4)
    axes[0].set_xlabel("number of clusters k")
    axes[0].set_ylabel("inertia (thousands)")
    axes[0].set_title("(a) within-cluster sum of squares", fontsize=9.5)
    axes[1].plot(ks, sil, "o-", color=COLORS["accent"], ms=4)
    axes[1].plot([best], [max(sil)], "o", color=COLORS["attack"], ms=7, zorder=4)
    axes[1].annotate(f"highest at k = {best}", (best, max(sil)), xytext=(best + 0.6, max(sil) + 0.012), fontsize=8.5)
    axes[1].set_xlabel("number of clusters k")
    axes[1].set_ylabel("mean silhouette")
    axes[1].set_ylim(0.25, 0.42)
    axes[1].set_title("(b) silhouette on 4,000 sampled records", fontsize=9.5)
    for ax in axes:
        ax.set_xticks(ks)
    fig.tight_layout()
    save(fig, "u04-silhouette-k")


def density_clustering():
    """k-means, DBSCAN and HDBSCAN on two synthetic data sets."""
    from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
    from sklearn.datasets import make_moons

    Xm, _ = make_moons(n_samples=400, noise=0.07, random_state=1)
    rng = np.random.default_rng(3)
    dense = rng.normal([0, 0], 0.15, size=(250, 2))
    sparse = rng.normal([2.2, 0.0], 0.6, size=(150, 2))
    Xd = np.vstack([dense, sparse])

    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Xm)
    dbm = DBSCAN(eps=0.15, min_samples=5).fit_predict(Xm)
    dbd = DBSCAN(eps=0.15, min_samples=5).fit_predict(Xd)
    hd = HDBSCAN(min_cluster_size=20, copy=True).fit_predict(Xd)

    palette = [COLORS["normal"], COLORS["gold"], COLORS["green"], COLORS["purple"], COLORS["attack"]]

    def draw(ax, X, lab, title):
        noise = lab == -1
        for k in sorted(set(lab) - {-1}):
            m = lab == k
            ax.scatter(X[m, 0], X[m, 1], s=6, color=palette[k % len(palette)], lw=0, rasterized=True)
        ax.scatter(X[noise, 0], X[noise, 1], s=10, marker="x", color=COLORS["gray"], lw=0.7, rasterized=True)
        n_cl = len(set(lab) - {-1})
        ax.set_title(title, fontsize=9)
        ax.text(0.03, 0.04, f"{n_cl} cluster{'s' if n_cl != 1 else ''}, {int(noise.sum())} noise",
                transform=ax.transAxes, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.2))
    draw(axes[0, 0], Xm, km, "(a) k-means, k = 2")
    draw(axes[0, 1], Xm, dbm, "(b) DBSCAN, eps = 0.15, min_samples = 5")
    draw(axes[1, 0], Xd, dbd, "(c) DBSCAN, same parameters, two densities")
    draw(axes[1, 1], Xd, hd, "(d) HDBSCAN, min_cluster_size = 20")
    handles = [Line2D([], [], marker="x", ls="", color=COLORS["gray"], label="noise (label -1)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "u04-density-clustering")
    return {"dbscan_moons_clusters": len(set(dbm) - {-1}), "dbscan_density_clusters": len(set(dbd) - {-1}),
            "dbscan_density_noise": int((dbd == -1).sum()), "hdbscan_clusters": len(set(hd) - {-1}),
            "hdbscan_noise": int((hd == -1).sum())}


# ---------------------------------------------------------------- Lesson 4.2

def pca_worked():
    """The worked 2-D PCA example of Lesson 4.2."""
    P = np.array([[1, 2], [2, 1], [3, 4], [4, 3], [5, 5]], float)
    m = P.mean(0)
    S = np.cov(P.T)
    w, V = np.linalg.eigh(S)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    v1 = V[:, 0] * np.sign(V[0, 0])
    v2 = V[:, 1] * np.sign(V[0, 1])
    q = np.array([4.0, 2.0])

    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    t = np.linspace(-3.6, 3.6, 2)
    ax.plot(m[0] + t * v1[0], m[1] + t * v1[1], color=COLORS["accent"], lw=1.0, zorder=1)
    ax.plot(m[0] + t * v2[0] * 0.75, m[1] + t * v2[1] * 0.75, color=COLORS["accent"], lw=1.0, ls="--", zorder=1)
    for p in P:
        proj = m + ((p - m) @ v1) * v1
        ax.plot([p[0], proj[0]], [p[1], proj[1]], color=COLORS["gray"], lw=0.8, zorder=2)
        ax.scatter(*proj, s=14, color=COLORS["gray"], zorder=3)
    ax.scatter(P[:, 0], P[:, 1], s=40, color=COLORS["normal"], zorder=4, label="data points")
    ax.scatter(*m, marker="+", s=120, color=COLORS["accent"], zorder=5, label="mean (3, 3)")
    projq = m + ((q - m) @ v1) * v1
    ax.plot([q[0], projq[0]], [q[1], projq[1]], color=COLORS["attack"], lw=1.2, zorder=2)
    ax.scatter(*q, s=46, marker="D", color=COLORS["attack"], zorder=4, label="new point (4, 2)")
    ax.annotate(f"PC1, variance {w[0]:.1f}", m + 3.1 * v1, xytext=(6, -2), textcoords="offset points", fontsize=8.5, va="top")
    ax.text(1.25, 5.0, f"PC2, variance {w[1]:.1f}", fontsize=8.5, ha="left", va="bottom")
    ax.annotate("residual of (4, 2):\nsquared length 2.0", (q + projq) / 2, xytext=(5.4, 1.2), fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=COLORS["gray"], lw=0.7))
    ax.set_xlabel("feature 1")
    ax.set_ylabel("feature 2")
    ax.set_xlim(-0.2, 7.2)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "u04-pca-worked")
    return w


def pca_variance():
    """Explained variance of the eleven principal components in Lab 4."""
    d = lab()["data"]
    evr = np.array(d["evr"])
    cum = np.cumsum(evr)
    n90 = d["n90"]
    k = np.arange(1, len(evr) + 1)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.bar(k, evr, color=COLORS["normal"], width=0.6, label="share of variance of each component")
    ax.plot(k, cum, "o-", color=COLORS["accent"], ms=4, label="cumulative share")
    ax.axhline(0.9, color=COLORS["gray"], ls=":", lw=1)
    ax.text(0.7, 0.915, "90%", fontsize=8.5, color=COLORS["gray"])
    ax.plot([n90], [cum[n90 - 1]], "o", color=COLORS["attack"], ms=8, zorder=4)
    ax.annotate(f"{n90} components: {cum[n90 - 1]:.1%}", (n90, cum[n90 - 1]), xytext=(n90 + 0.4, 0.70), fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=COLORS["gray"], lw=0.7))
    ax.set_xticks(k)
    ax.set_xlabel("principal component")
    ax.set_ylabel("share of total variance")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.38))
    save(fig, "u04-pca-variance")


def pca_projection():
    """Training records of Lab 4 on the first two principal components, by label and by DBSCAN cluster."""
    d = lab()["data"]
    P = np.array(d["proj"])
    lab_ = np.array(d["proj_label"])
    db = np.array(d["dbscan_label"])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5), sharex=True, sharey=True)
    ax = axes[0]
    ax.scatter(P[lab_ == 0, 0], P[lab_ == 0, 1], s=3, color=COLORS["normal"], alpha=0.4, lw=0, label="normal", rasterized=True)
    ax.scatter(P[lab_ == 1, 0], P[lab_ == 1, 1], s=9, color=COLORS["attack"], lw=0, label="attack", rasterized=True)
    ax.set_title("(a) colored by label", fontsize=9.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, markerscale=2)
    ax = axes[1]
    pal = [COLORS["normal"], COLORS["gold"], COLORS["green"], COLORS["purple"], COLORS["accent"]]
    for k in sorted(set(db) - {-1}):
        m = db == k
        ax.scatter(P[m, 0], P[m, 1], s=3, color=pal[k % len(pal)], alpha=0.5, lw=0, label=f"cluster {k + 1}", rasterized=True)
    m = db == -1
    ax.scatter(P[m, 0], P[m, 1], s=10, marker="x", color=COLORS["accent"], lw=0.7, label="noise", rasterized=True)
    ax.set_title("(b) DBSCAN clusters and noise", fontsize=9.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, markerscale=2, columnspacing=0.8)
    for a in axes:
        a.set_xlabel("PC1 (standardized units)")
    axes[0].set_ylabel("PC2 (standardized units)")
    fig.tight_layout()
    save(fig, "u04-pca-projection")


# ---------------------------------------------------------------- Lesson 4.3

def isolation():
    """How an isolation tree separates an outlier and an inner point, and the score of Liu et al. (2008)."""
    rng = np.random.default_rng(7)
    X = rng.normal(0, 1, size=(60, 2))
    outlier = np.array([3.4, 3.0])
    inner = X[np.argmin((X ** 2).sum(1))].copy()
    data = np.vstack([X, outlier])

    def path(target, seed):
        r = np.random.default_rng(seed)
        S = data.copy()
        box = [S[:, 0].min(), S[:, 0].max(), S[:, 1].min(), S[:, 1].max()]
        cuts = []
        while len(S) > 1:
            q = r.integers(0, 2)
            lo, hi = S[:, q].min(), S[:, q].max()
            if lo == hi:
                continue
            p = r.uniform(lo, hi)
            cuts.append((q, p, list(box)))
            if target[q] < p:
                S = S[S[:, q] < p]
                if q == 0:
                    box[1] = p
                else:
                    box[3] = p
            else:
                S = S[S[:, q] >= p]
                if q == 0:
                    box[0] = p
                else:
                    box[2] = p
        return cuts

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, target, seed, title in ((axes[0], outlier, 11, "(a) isolating an outlier"),
                                     (axes[1], inner, 11, "(b) isolating an inner point")):
        cuts = path(target, seed)
        ax.scatter(data[:, 0], data[:, 1], s=8, color=COLORS["normal"], lw=0)
        ax.scatter(*target, s=40, color=COLORS["attack"], zorder=4)
        for q, p, b in cuts:
            if q == 0:
                ax.plot([p, p], [b[2], b[3]], color=COLORS["accent"], lw=0.7)
            else:
                ax.plot([b[0], b[1]], [p, p], color=COLORS["accent"], lw=0.7)
        ax.set_title(title, fontsize=9)
        ax.text(0.03, 0.96, f"{len(cuts)} splits", transform=ax.transAxes, va="top", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
    n = 256
    c = 2 * (math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n
    # The height limit is 8 edges, so the longest path is 8 + c(248).
    longest = 8 + 2 * (math.log(247) + 0.5772156649) - 2 * 247 / 248
    h = np.linspace(0, longest, 200)
    ax = axes[2]
    ax.plot(h, 2 ** (-h / c), color=COLORS["accent"])
    ax.axvline(c, color=COLORS["gray"], ls=":", lw=1)
    ax.axhline(0.5, color=COLORS["gray"], ls=":", lw=1)
    ax.text(c + 0.5, 0.78, f"c(256)\n= {c:.2f}", fontsize=8)
    ax.set_xlabel("average path length E[h(x)]")
    ax.set_ylabel("score s")
    ax.set_title("(c) score for n = 256", fontsize=9)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    save(fig, "u04-isolation")


NAMES = [("iforest", "isolation forest"), ("lof", "LOF"), ("ocsvm", "one-class SVM")]


def ap_settings():
    """AP of three detectors trained on clean and on contaminated data, Lab 4."""
    L = lab()
    ap, base = L["data"]["ap"], L["results"]["test_base_rate"]
    x = np.arange(len(NAMES))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    b1 = ax.bar(x - 0.18, [ap[f"{k}_novelty"] for k, _ in NAMES], 0.34, color=COLORS["normal"],
                label="trained on normal records of days 0 to 9")
    b2 = ax.bar(x + 0.18, [ap[f"{k}_contaminated"] for k, _ in NAMES], 0.34, color=COLORS["gold"],
                label="trained on all records of days 0 to 9")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}", ha="center", fontsize=8.5)
    ax.axhline(base, color=COLORS["gray"], ls=":", lw=1)
    ax.text(2.42, base + 0.012, "random ranking" + chr(10) + f"({base:.3f})", fontsize=8, ha="left", va="bottom", color=COLORS["gray"])
    ax.set_xlim(-0.5, 2.95)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in NAMES])
    ax.set_ylabel("AP on days 10 to 13")
    ax.set_ylim(0, 0.75)
    ax.legend(loc="upper center", ncol=2, fontsize=8.5)
    save(fig, "u04-ap-settings")


def precision_at_k():
    """Precision at k on the test days of Lab 4, both training settings."""
    L = lab()
    d = L["data"]
    k = np.array(d["k_grid"])
    base = L["results"]["test_base_rate"]
    cols = {"iforest": COLORS["normal"], "lof": COLORS["green"], "ocsvm": COLORS["purple"]}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    for ax, setting, title in ((axes[0], "novelty", "(a) trained on normal records"),
                               (axes[1], "contaminated", "(b) trained on all records")):
        for key, name in NAMES:
            ax.plot(k, d["prec_k"][f"{key}_{setting}"], color=cols[key], lw=1.3, label=name)
        ax.axhline(base, color=COLORS["gray"], ls=":", lw=1)
        ax.axvline(100, color=COLORS["gray"], ls="--", lw=0.8)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("k, number of top-ranked records reviewed")
        ax.set_ylim(0, 1.03)
    axes[0].text(105, 0.06, "budget of 100", fontsize=8, color=COLORS["gray"])
    axes[0].set_ylabel("precision at k")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "u04-precision-at-k")


def false_alarms():
    """Benign behaviors behind the false alarms among the top-ranked test records, Lab 4."""
    L = lab()
    d = L["data"]
    top = L["results"]["top_reviewed"]
    cats = ["web", "dns", "mail", "admin", "backup", "misconfigured service"]
    cols = [COLORS["light"], COLORS["gray"], "#B9C7D6", COLORS["green"], COLORS["gold"], COLORS["purple"]]
    rows = [("all normal" + chr(10) + "test records", d["normal_share"])]
    for key, name in NAMES:
        fa = d["false_alarms"][f"{key}_novelty"]
        tot = sum(fa.values())
        rows.append((name + chr(10) + f"({tot} false alarms)",{c: fa.get(c, 0) / tot for c in cats}))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    y = np.arange(len(rows))[::-1]
    for yi, (label, shares) in zip(y, rows):
        left = 0.0
        for c, col in zip(cats, cols):
            v = shares.get(c, 0.0)
            ax.barh(yi, v, left=left, color=col, edgecolor="white", linewidth=1, height=0.6)
            if v >= 0.07:
                ax.text(left + v / 2, yi, f"{v:.0%}", ha="center", va="center", fontsize=8)
            left += v
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"share of records (false alarms: among the top {top} of each ranking)")
    ax.grid(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols]
    ax.legend(handles, cats, loc="upper center", bbox_to_anchor=(0.4, -0.25), ncol=6, fontsize=8, handlelength=1)
    save(fig, "u04-false-alarms")


if __name__ == "__main__":
    print("k-means objective:", kmeans_steps())
    silhouette_k()
    print(density_clustering())
    print("PCA eigenvalues:", pca_worked())
    pca_variance()
    pca_projection()
    isolation()
    ap_settings()
    precision_at_k()
    false_alarms()

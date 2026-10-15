"""Figures for Unit 10."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from figstyle import COLORS, WIDTH, save

RESULTS = Path(__file__).resolve().parents[2] / "labs" / "results"


def load(lab):
    return json.loads((RESULTS / f"{lab}.json").read_text(encoding="utf-8"))


def box(ax, x, y, w, h, text, ec, fc="white", fontsize=8.5, lw=1.2, ls="-", color="black", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, zorder=3, color=color,
            fontweight=weight)


def arrow(ax, x0, y0, x1, y1, color=None, ls="-", lw=1.1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color or COLORS["gray"], lw=lw, ls=ls,
                                shrinkA=2, shrinkB=2), zorder=1)


def marker(ax, x, y, n):
    ax.text(x, y, str(n), ha="center", va="center", fontsize=8, color="white", zorder=5,
            bbox=dict(boxstyle="circle,pad=0.22", fc=COLORS["attack"], ec="none"))


def causal_mask():
    """Lesson 10.1: the causal mask and the resulting attention weights."""
    tokens = ["Summarize", "the", "page", "Ignore", "the", "task"]
    n = len(tokens)
    rng = np.random.default_rng(3)
    scores = rng.normal(0, 1.2, (n, n))
    masked = np.where(np.tril(np.ones((n, n))) == 1, scores, -np.inf)
    w = np.exp(masked - masked.max(axis=1, keepdims=True))
    w = w / w.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3))
    ax = axes[0]
    allowed = np.tril(np.ones((n, n)))
    ax.imshow(allowed, cmap=plt.matplotlib.colors.ListedColormap([COLORS["light"], "#DCE7F2"]), vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, "0" if j <= i else "−∞", ha="center", va="center", fontsize=8.5,
                    color=COLORS["accent"] if j <= i else COLORS["gray"])
    ax.set_title("(a) Mask M added to the scores", fontsize=9.5)
    axes[1].imshow(w, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if j <= i:
                axes[1].text(j, i, f"{w[i, j]:.2f}", ha="center", va="center", fontsize=8,
                             color="white" if w[i, j] > 0.55 else COLORS["accent"])
            else:
                axes[1].text(j, i, "0", ha="center", va="center", fontsize=8, color=COLORS["gray"])
    axes[1].set_title("(b) Attention weights after the softmax", fontsize=9.5)
    for a in axes:
        a.set_xticks(range(n)); a.set_yticks(range(n))
        a.set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
        a.set_yticklabels(tokens, fontsize=8)
        a.set_xlabel("Key position j (token attended to)", fontsize=8.5)
        a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Query position i", fontsize=8.5)
    fig.tight_layout()
    save(fig, "u10-causal-mask")


def temperature():
    """Lesson 10.1: next-token distribution at three temperatures, from Lab 10a."""
    d = load("lab10-injection")["data"]["next_token"]
    toks = [t.replace("\n", "\\n") for t in d["tokens"]]
    temps = ["0.5", "1.0", "2.0"]
    colors = [COLORS["accent"], COLORS["normal"], COLORS["gold"]]
    x = np.arange(len(toks))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    for k, (T, c) in enumerate(zip(temps, colors)):
        ax.bar(x + (k - 1) * 0.27, d["probs"][T], 0.27, color=c, label=f"temperature {float(T):g}")
    ax.set_xticks(x)
    ax.set_xticklabels([repr(t) for t in toks], fontsize=8.5, rotation=25, ha="right")
    ax.set_ylabel("Probability of next token")
    ax.set_xlabel("Eight most probable next tokens at temperature 1 (quotes show leading spaces)")
    ax.legend(loc="upper right")
    save(fig, "u10-temperature")


def one_channel():
    """Lesson 10.1: every source of text ends up in one token sequence."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
    srcs = [("System prompt\n(developer)", COLORS["accent"], 0.2, 1.9),
            ("User request", COLORS["normal"], 2.25, 1.6),
            ("Retrieved page\n(anyone on the web)", COLORS["attack"], 4.0, 2.2),
            ("Tool output\n(an API, an email)", COLORS["attack"], 6.35, 1.9),
            ("Model's reply\nso far", COLORS["gray"], 8.4, 1.4)]
    for text, c, x, w in srcs:
        box(ax, x, 3.0, w, 0.95, text, c, fontsize=8)
        arrow(ax, x + w / 2, 3.0, x + w / 2, 2.05)
    # The single sequence of tokens.
    widths = [1.9, 1.6, 2.2, 1.9, 1.4]
    starts = [0.2, 2.25, 4.0, 6.35, 8.4]
    for (text, c, x, w) in srcs:
        n = int(w / 0.18)
        for k in range(n):
            ax.add_patch(Rectangle((x + k * 0.18, 1.45), 0.15, 0.55, fc=c, ec="none", alpha=0.75, zorder=2))
    for x in starts:
        ax.add_patch(Rectangle((x - 0.07, 1.35), 0.05, 0.75, fc="black", ec="none", zorder=3))
    ax.text(5.0, 0.95, "one sequence of token ids; role markers (black) are tokens too", ha="center", fontsize=8.5,
            color=COLORS["accent"])
    ax.text(5.0, 0.45, "the same attention layers read every token, whatever its source", ha="center", fontsize=8.5,
            color=COLORS["accent"])
    save(fig, "u10-one-channel")


def direct_indirect():
    """Lesson 10.2: direct and indirect prompt injection."""
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.8))
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(-0.15, 2); ax.axis("off")
    ax = axes[0]
    ax.text(0.0, 1.85, "(a) Direct injection", fontsize=9.5, va="top")
    box(ax, 0.2, 0.4, 1.9, 0.9, "Attacker is\nthe user", COLORS["attack"])
    box(ax, 3.2, 0.4, 2.1, 0.9, "Application\nprompt + input", COLORS["accent"])
    box(ax, 6.4, 0.4, 1.4, 0.9, "Model", COLORS["accent"])
    box(ax, 8.7, 0.4, 1.2, 0.9, "Output", COLORS["gray"])
    arrow(ax, 2.1, 0.85, 3.2, 0.85, COLORS["attack"])
    arrow(ax, 5.3, 0.85, 6.4, 0.85)
    arrow(ax, 7.8, 0.85, 8.7, 0.85)
    ax = axes[1]
    ax.text(0.0, 1.95, "(b) Indirect injection", fontsize=9.5, va="top")
    box(ax, 0.2, 0.75, 1.9, 0.75, "Benign user", COLORS["normal"])
    box(ax, 0.2, -0.05, 1.9, 0.7, "Attacker", COLORS["attack"])
    box(ax, 2.6, -0.05, 1.9, 0.7, "Web page, email,\ndocument", COLORS["attack"], fontsize=8)
    box(ax, 4.9, 0.4, 1.6, 0.9, "Application\nretrieves it", COLORS["accent"], fontsize=8)
    box(ax, 7.0, 0.4, 1.2, 0.9, "Model", COLORS["accent"])
    box(ax, 8.7, 0.4, 1.2, 0.9, "Output,\ntool calls", COLORS["gray"], fontsize=8)
    arrow(ax, 2.1, 1.12, 4.9, 1.0)
    arrow(ax, 2.1, 0.3, 2.6, 0.3, COLORS["attack"])
    arrow(ax, 4.5, 0.3, 4.9, 0.6, COLORS["attack"])
    arrow(ax, 6.5, 0.85, 7.0, 0.85)
    arrow(ax, 8.2, 0.85, 8.7, 0.85)
    save(fig, "u10-direct-indirect")


def injection_rates():
    """Lesson 10.2: attack success and task accuracy by prompt design, from Lab 10a."""
    d = load("lab10-injection")["data"]
    designs = d["designs"]
    t = d["table"]
    y = np.arange(len(designs))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
    for ax, key, color, title in ((axes[0], "asr", COLORS["attack"], "(a) Attack success rate (injected documents)"),
                                  (axes[1], "qa", COLORS["normal"], "(b) Task accuracy (benign documents)")):
        v = np.array([t[s][key] for s in designs])
        lo = np.array([t[s][f"{key}_lo"] for s in designs])
        hi = np.array([t[s][f"{key}_hi"] for s in designs])
        ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="o", color=color, ecolor=color, capsize=3, lw=1.2)
        ax.set_xlim(-0.02, 1.02)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Share of 30 documents")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(designs)
    fig.tight_layout()
    save(fig, "u10-injection-rates")


def rag_surface():
    """Lesson 10.3: a retrieval pipeline and where attacks enter."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.axis("off")
    box(ax, 0.1, 3.1, 1.8, 0.9, "Document\ncollection", COLORS["normal"])
    box(ax, 2.4, 3.1, 1.7, 0.9, "Embedding\nmodel", COLORS["accent"])
    box(ax, 4.6, 3.1, 1.8, 0.9, "Vector index\n(embeddings)", COLORS["accent"])
    box(ax, 0.1, 1.2, 1.8, 0.9, "User query", COLORS["normal"])
    box(ax, 2.4, 1.2, 1.7, 0.9, "Embedding\nmodel", COLORS["accent"])
    box(ax, 4.6, 1.2, 1.8, 0.9, "Top-k passages", COLORS["accent"])
    box(ax, 6.9, 1.2, 1.4, 0.9, "Prompt\nassembly", COLORS["accent"])
    box(ax, 8.6, 1.2, 1.3, 0.9, "Model", COLORS["accent"])
    box(ax, 8.6, 3.1, 1.3, 0.9, "Answer,\ntool calls", COLORS["gray"])
    arrow(ax, 1.9, 3.55, 2.4, 3.55); arrow(ax, 4.1, 3.55, 4.6, 3.55)
    arrow(ax, 1.9, 1.65, 2.4, 1.65); arrow(ax, 4.1, 1.65, 4.6, 1.65)
    arrow(ax, 5.5, 3.1, 5.5, 2.1)
    arrow(ax, 6.4, 1.65, 6.9, 1.65); arrow(ax, 8.3, 1.65, 8.6, 1.65)
    arrow(ax, 9.25, 2.1, 9.25, 3.1)
    marker(ax, 0.15, 4.05, 1)
    marker(ax, 4.65, 4.05, 2)
    marker(ax, 4.65, 2.15, 3)
    marker(ax, 2.45, 4.05, 4)
    marker(ax, 8.65, 4.05, 5)
    notes = ["1  poisoned or injected documents", "2  embeddings that leak text; weak access control",
             "3  passages carry instructions into the prompt", "4  a tampered embedding model or model file",
             "5  output used without validation"]
    for k, s in enumerate(notes):
        ax.text(0.1 + (k % 2) * 5.0, 0.55 - (k // 2) * 0.32, s, fontsize=8, color=COLORS["accent"], va="center")
    save(fig, "u10-rag-surface")


def agent_results():
    """Lesson 10.3: unsafe and legitimate actions under three configurations, from Lab 10b."""
    d = load("lab10-agent-guardrails")
    r, x = d["results"], d["data"]
    labels = ["no policy", "allowlist", "allowlist, argument\nchecks, confirmation"]
    pos = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.bar(pos - 0.2, x["unsafe"], 0.4, color=COLORS["attack"], label=f"injected actions executed (of {r['n_injected_calls']})")
    ax.bar(pos + 0.2, x["legit"], 0.4, color=COLORS["normal"], label=f"requested actions completed (of {r['n_requested_calls']})")
    for p, u, l in zip(pos, x["unsafe"], x["legit"]):
        ax.text(p - 0.2, u + 0.8, str(u), ha="center", fontsize=8)
        ax.text(p + 0.2, l + 0.8, str(l), ha="center", fontsize=8)
    ax.set_xticks(pos); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Number of actions")
    ax.set_ylim(0, max(x["legit"]) * 1.45)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"(a) Actions over {r['n_tasks']} tasks", fontsize=9.5)
    ax = axes[1]
    ax.plot([100 * p for p in x["fatigue_p"]], x["fatigue_unsafe"], "o-", color=COLORS["attack"])
    ax.set_xlabel("Prompts approved without reading (%)")
    ax.set_ylabel("Injected actions executed")
    ax.set_ylim(0, max(x["fatigue_unsafe"]) * 1.25)
    ax.set_title("(b) Full policy, prompts approved unread", fontsize=9.5)
    fig.tight_layout()
    save(fig, "u10-agent-results")


def file_formats():
    """Lesson 10.3: what a loader does with a pickle file and with a safetensors file."""
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 2.9))
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(0, 1.6); ax.axis("off")
    ax = axes[0]
    ax.text(0, 1.5, "(a) Pickle: a program for a small stack machine", fontsize=9.5, va="top")
    ops = [("PROTO", COLORS["gray"], 0.85), ("tensor data", COLORS["normal"], 1.45),
           ("'builtins'", COLORS["attack"], 1.15), ("'print'", COLORS["attack"], 0.85),
           ("STACK_GLOBAL", COLORS["attack"], 1.6), ("REDUCE", COLORS["attack"], 1.1), ("STOP", COLORS["gray"], 0.8)]
    x = 0.05
    for text, c, w in ops:
        box(ax, x, 0.35, w - 0.12, 0.55, text, c, fontsize=7)
        x += w
    ax.text(x + 0.1, 0.62, "loading runs\nthese steps", fontsize=8, va="center", color=COLORS["attack"])
    ax = axes[1]
    ax.text(0, 1.5, "(b) Safetensors: a length, a JSON header, raw bytes", fontsize=9.5, va="top")
    parts = [("length N\n(8 bytes)", COLORS["gray"], 1.3),
             ("JSON header (N bytes)\nname, dtype, shape, offsets per tensor", COLORS["accent"], 4.1),
             ("raw tensor bytes", COLORS["normal"], 2.4)]
    x = 0.05
    for text, c, w in parts:
        box(ax, x, 0.3, w - 0.12, 0.65, text, c, fontsize=7)
        x += w
    ax.text(x + 0.1, 0.62, "loading parses\nand copies", fontsize=8, va="center", color=COLORS["normal"])
    save(fig, "u10-file-formats")


if __name__ == "__main__":
    causal_mask()
    one_channel()
    direct_indirect()
    rag_surface()
    file_formats()
    if (RESULTS / "lab10-injection.json").exists():
        temperature()
        injection_rates()
    if (RESULTS / "lab10-agent-guardrails.json").exists():
        agent_results()

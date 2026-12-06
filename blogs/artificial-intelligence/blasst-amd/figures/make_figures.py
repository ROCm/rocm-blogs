#!/usr/bin/env python3
"""Generate figures for the BLASST-on-AMD ROCm blog post.

Every number here is transcribed from working/WRITING_CONTEXT.md.
No data is synthesised except the clearly-labelled schematic in fig 1.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

# write the figures next to this script, regardless of the current directory
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- style
RED = "#C8102E"       # AMD red
DARK = "#2B2B2B"
BLUE = "#2A6EBB"
TEAL = "#1B998B"
GOLD = "#E8A33D"
GREY = "#B9BDC1"
LIGHT = "#E8EAEC"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#888888",
    "axes.labelcolor": DARK,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
})


def save(fig, name):
    path = os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)


# ============================================================ 1. skip rule
def fig_skip_rule():
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 57)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=9.2, tc=DARK, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.6,rounding_size=1.2",
                                    facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, color=DARK, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=13, color=color,
                                     linewidth=1.3, linestyle=ls,
                                     shrinkA=0, shrinkB=0))

    ax.text(2, 54.0, "Per K/V tile $j$ of the FlashAttention inner loop",
            fontsize=11.5, fontweight="bold", color=DARK)
    ax.text(2, 50.3, "Schematic. The shaded band is paid on every tile, "
                     "skipped or not; only the dashed box can be saved.",
            fontsize=8.6, color="#666666", style="italic")

    # always-paid band
    ax.add_patch(Rectangle((1.5, 20.0), 48.5, 14.0, facecolor=LIGHT,
                           edgecolor="none", zorder=0))
    ax.text(25.7, 32.4, "always executed", fontsize=8.6, color="#777777",
            ha="center", style="italic")

    box(3, 23, 19, 8,
        "1. $S_{ij} = Q_i K_j^{\\top}$\nscores (BMM1)", "white", BLUE)
    box(29, 23, 19, 8,
        "2. $\\tilde{m}_i^{(j)}=\\mathrm{rowmax}(S_{ij})$\ntile maximum",
        "white", BLUE)
    arrow(22.3, 27, 28.7, 27)

    # decision
    box(55, 21.8, 22, 10.4,
        "BLASST test\n$\\tilde{m}_i^{(j)} - m_i^{(j)} < \\ln\\lambda$ ?",
        "white", RED, bold=True, tc=RED)
    arrow(48.3, 27, 54.7, 27)

    # yes branch
    box(82, 35.0, 16, 8.0, "skip tile", "#FBE9EC", RED, bold=True, tc=RED)
    arrow(77.5, 29.5, 81.9, 36.5, color=RED)
    ax.text(78.3, 40.5, "all 128 rows\nagree", fontsize=8.2, color=RED,
            ha="right", va="center")

    # no branch
    box(82, 8.0, 16, 15.5,
        "3. $\\tilde{P}_{ij}=\\exp(\\cdot)$\nrescale $l_i$, $m_i$\nload $V_j$\n"
        "$\\tilde{P}_{ij}V_j$ (BMM2)", "white", TEAL)
    arrow(77.5, 25.0, 81.9, 20.0, color=TEAL)
    ax.text(78.3, 14.0, "otherwise", fontsize=8.2, color=TEAL,
            ha="right", va="center")

    # saved-work bracket
    ax.add_patch(Rectangle((80.3, 6.6), 19.4, 18.2, facecolor="none",
                           edgecolor=GREY, linewidth=1.2, linestyle=(0, (4, 3))))
    ax.text(90, 4.3, "work saved by skipping", fontsize=8.6,
            color="#666666", ha="center", style="italic")

    # loop back to the next tile
    arrow(90, 43.5, 90, 46.0, color=RED)
    ax.plot([90, 12.5], [46.0, 46.0], color=RED, lw=1.3)
    arrow(12.5, 46.0, 12.5, 32.0, color=RED)
    ax.text(51, 47.0, "next tile $j+1$", fontsize=8.4, color=RED,
            ha="center", va="bottom")

    save(fig, "blasst-skip-rule.png")


# ======================================================= 2. port baseline
def fig_port_baseline():
    layers = ["L0", "L7", "L18", "L27", "L35", "all 5"]
    elision = [0.6, 71.9, 32.6, 58.8, 59.9, 44.8]
    speedup = [0.863, 0.934, 0.891, 0.879, 0.899, 0.893]

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(len(layers))
    ax.bar(x, elision, width=0.58, color=GREY, zorder=2,
           edgecolor=["none"] * 5 + [DARK], linewidth=1.6)
    ax.set_ylabel("tile elision (%)", color=DARK)
    ax.set_ylim(0, 100)
    ax.set_xticks(x, layers)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, speedup, "o-", color=RED, lw=2, ms=7, zorder=5,
             label="speedup vs dense")
    ax2.axhline(1.0, color=RED, ls="--", lw=1.1, alpha=0.6, zorder=4)
    ax2.set_ylim(0.80, 1.60)
    ax2.set_ylabel("speedup vs dense (x)", color=RED)
    ax2.tick_params(axis="y", colors=RED)
    ax2.spines["right"].set_color(RED)
    for xi, s in zip(x, speedup):
        dy = 10 if xi == 0 else -17
        ax2.annotate(f"{s:.3f}x", (xi, s), textcoords="offset points",
                     xytext=(0, dy), ha="center", fontsize=8.5, color=RED)
    ax2.text(-0.45, 1.015, "break-even", fontsize=8.2,
             color=RED, ha="left", va="bottom", alpha=0.85)

    ax.set_title("The straight port: tiles are skipped, time is not saved")
    fig.text(0.5, -0.045,
             "AITER unified_attention 2D, MI355X, Qwen3-8B bf16, RULER 32K "
             "(13 tasks), $\\lambda$ = 0.02878, BLASST performance after porting",
             ha="center", fontsize=8.3, color="#666666")
    save(fig, "triton/port-baseline.png")


# ===================================================== 3. GQA tile packing
def fig_gqa_packing():
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.05, 1]})

    # (a) rows wanting to skip vs tiles skipped
    labels = ["rows that\nwant to skip", "tiles actually\nskipped"]
    uni = [86.40, 44.60]
    mha = [86.11, 56.53]
    x = np.arange(2)
    w = 0.34
    axa.bar(x - w / 2, uni, w, label="unified_attention 2D\n(4 heads per tile)",
            color=RED, zorder=2)
    axa.bar(x + w / 2, mha, w, label="Triton MHA\n(1 head per tile)",
            color=BLUE, zorder=2)
    for xi, v in zip(x - w / 2, uni):
        axa.annotate(f"{v:.2f}%", (xi, v), xytext=(0, 4), fontsize=8.6,
                     textcoords="offset points", ha="center", color=RED)
    for xi, v in zip(x + w / 2, mha):
        axa.annotate(f"{v:.2f}%", (xi, v), xytext=(0, 4), fontsize=8.6,
                     textcoords="offset points", ha="center", color=BLUE)
    axa.set_xticks(x, labels)
    axa.set_ylim(0, 122)
    axa.set_yticks([0, 20, 40, 60, 80, 100])
    axa.set_ylabel("fraction (%)")
    axa.yaxis.grid(True, zorder=0)
    axa.set_axisbelow(True)
    axa.legend(fontsize=8.2, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.02), columnspacing=1.0)
    axa.set_title("(a) Same rows, different tiles", fontsize=10.5)
    axa.annotate("", xy=(1.17, 56.53), xytext=(1.17, 44.60),
                 arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.1))
    axa.text(1.22, 50.5, "11.9 pts", fontsize=8.6, color=DARK, va="center")

    # (b) per-task gap
    tasks = ["qa_1", "niah_\nmultivalue", "niah_single_1,\nvt, cwe"]
    base = [2.0, 6.6, 15.5]
    extra = [0.0, 0.0, 17.9 - 15.5]
    axb.bar(tasks, base, width=0.5, color=GOLD, zorder=2)
    axb.bar(tasks, extra, width=0.5, bottom=base, color=GOLD, alpha=0.45,
            hatch="//", edgecolor=GOLD, zorder=2)
    for xi, (b, e) in enumerate(zip(base, extra)):
        lbl = f"{b:.1f}" if e == 0 else f"{b:.1f}-{b + e:.1f}"
        axb.annotate(lbl, (xi, b + e), xytext=(0, 4), fontsize=8.8,
                     textcoords="offset points", ha="center", color=DARK)
    axb.set_ylabel("elision lost to GQA packing (pts)")
    axb.set_ylim(0, 22)
    axb.yaxis.grid(True, zorder=0)
    axb.set_axisbelow(True)
    axb.tick_params(axis="x", labelsize=8.4)
    axb.set_title("(b) The cost depends on how alike the heads are",
                  fontsize=10.5)
    axb.text(0.03, 0.96,
             "the last three tasks are reported\nas a single range in our notes",
             transform=axb.transAxes, fontsize=7.8, color="#666666",
             va="top", style="italic")

    fig.suptitle("Packing four GQA heads into one 128-row tile costs "
                 "~12 points of tile elision", fontsize=11.5,
                 fontweight="bold", color=DARK, y=1.03)
    fig.text(0.5, -0.09,
             "MI355X, Qwen3-8B real activations, $\\lambda$ = 0.02878, "
             "identical 128x64 tiles in both kernels, each kernel's own "
             "skip counter [E12]",
             ha="center", fontsize=8.3, color="#666666")
    fig.tight_layout()
    save(fig, "triton/gqa-packing.png")


# =================================================== 4. chiplet imbalance
def fig_chiplet_imbalance():
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.5, 1]})

    tiles = np.array([136, 210, 34, 4, 2, 210, 14, 8])  # thousands
    mean = tiles.mean()
    xcd = np.arange(8)
    cols = [RED if t == tiles.max() else GREY for t in tiles]
    axa.bar(xcd, tiles, width=0.62, color=cols, zorder=2)
    axa.axhline(mean, color=DARK, ls="--", lw=1.2, zorder=3)
    axa.text(7.45, mean + 7, f"mean {mean:.1f}k", fontsize=8.6, color=DARK,
             ha="right")
    for xi, t in zip(xcd, tiles):
        axa.annotate(f"{t}k", (xi, t), xytext=(0, 4), fontsize=8.4,
                     textcoords="offset points", ha="center", color=DARK)
    axa.set_xticks(xcd, [f"XCD {i}" for i in xcd], fontsize=8.6)
    axa.set_xlabel("with 8 KV heads, XCD $i$ runs every workgroup of KV head $i$",
                   fontsize=8.6)
    axa.set_ylabel("K/V tiles computed (thousands)")
    axa.set_ylim(0, 245)
    axa.yaxis.grid(True, zorder=0)
    axa.set_axisbelow(True)
    axa.set_title("(a) One KV head per chiplet, and the heads differ",
                  fontsize=10.5)
    axa.annotate("2.72x the mean\n-> the launch waits on this chiplet",
                 xy=(1, 210), xytext=(2.6, 228), fontsize=8.4, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))

    arms = ["grid order\n(baseline)", "atomic ticket\n(head-major)"]
    vals = [2.72, 1.01]
    axb.bar(arms, vals, width=0.5, color=[RED, TEAL], zorder=2)
    axb.axhline(1.0, color=DARK, ls="--", lw=1.1, zorder=3)
    for xi, v in enumerate(vals):
        axb.annotate(f"{v:.2f}x", (xi, v), xytext=(0, 4), fontsize=9.5,
                     textcoords="offset points", ha="center", color=DARK,
                     fontweight="bold")
    axb.set_ylabel("busiest chiplet / mean chiplet")
    axb.set_ylim(0, 3.2)
    axb.yaxis.grid(True, zorder=0)
    axb.set_axisbelow(True)
    axb.set_title("(b) Ticket placement removes it", fontsize=10.5)
    axb.text(0.5, -0.30, "simulated on the measured\nper-workgroup tile counts",
             transform=axb.transAxes, fontsize=7.8, color="#666666",
             ha="center", style="italic")

    fig.suptitle("Data-dependent skipping turns the workgroup-to-XCD mapping "
                 "into load imbalance", fontsize=11.5, fontweight="bold",
                 color=DARK, y=1.03)
    fig.text(0.5, -0.10,
             "MI355X, Qwen3-8B layer 7, RULER task fwe at 32K, "
             "$\\lambda$ = 0.02878; offline replay of the kernel's skip rule "
             "on captured Q/K",
             ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout()
    save(fig, "triton/chiplet-imbalance.png")


# ================================================== 5. scheduling factorial
def fig_scheduling_factorial():
    arms = ["neither", "descending-q\nonly", "ticket\nonly", "both"]
    dense = [1.000, 1.081, 0.870, 1.093]
    blasst = [1.000, 1.069, 1.059, 1.281]

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(4)
    w = 0.36
    b1 = ax.bar(x - w / 2, dense, w, label="dense", color=GREY, zorder=2)
    b2 = ax.bar(x + w / 2, blasst, w, label="BLASST ($\\lambda$ = 0.02878)",
                color=RED, zorder=2)
    ax.axhline(1.0, color=DARK, ls="--", lw=1.1, zorder=3)
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.3f}x",
                        (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8.3, color=DARK)
    ax.set_xticks(x, arms)
    ax.set_ylim(0.8, 1.40)
    ax.set_ylabel("time ratio vs the 'neither' arm (x)")
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=9)
    ax.text(2, 1.345, "ticket alone hands out\nshortest-job-first",
            fontsize=8.4, color=DARK, ha="center", va="top", style="italic")
    ax.axvspan(2.52, 3.48, color="#F7F7F7", zorder=0)

    ax.set_title("The two scheduling changes only pay off together")
    fig.text(0.5, -0.05,
             "AITER unified_attention 2D, MI355X, Qwen3-8B, RULER tasks qa_1 / "
             "niah_multivalue / cwe, 50 prompts x 36 layers, paired within "
             "prompt [E6]",
             ha="center", fontsize=8.3, color="#666666")
    save(fig, "triton/scheduling-factorial.png")


# ===================================================== 6. ablation by layer
def fig_ablation():
    labels = ["L0\n(0.6%)", "L7\n(71.9%)", "L18\n(32.6%)", "L27\n(58.8%)",
              "L35\n(59.9%)", "all 5\n(44.8%)", "floor\n(0%)"]
    port = [0.863, 0.934, 0.891, 0.879, 0.899, 0.893, 0.864]
    a = [0.926, 1.362, 1.069, 1.239, 1.245, 1.147, 0.923]
    ab = [0.981, 1.516, 1.143, 1.346, 1.356, 1.240, 0.981]

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(labels))
    w = 0.26
    bars = [
        ax.bar(x - w, port, w, label="port only", color=GREY, zorder=2),
        ax.bar(x, a, w, label="+ ticket scheduling", color=BLUE,
               zorder=2),
        ax.bar(x + w, ab, w, label="+ ticket scheduling + chain-dot fix",
               color=RED, zorder=2),
    ]
    ax.axhline(1.0, color=DARK, ls="--", lw=1.1, zorder=3)
    for bs in bars:
        for b in bs:
            ax.annotate(f"{b.get_height():.2f}",
                        (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7.4, color=DARK, rotation=90)
    ax.set_xticks(x, labels, fontsize=8.6)
    ax.set_ylim(0.8, 1.92)
    ax.set_yticks([0.8, 1.0, 1.2, 1.4, 1.6])
    ax.set_ylabel("speedup vs dense (x)")
    ax.set_xlabel("Qwen3-8B layer (tile elision)")
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=9, ncol=1)
    ax.axvspan(4.5, 6.5, color="#F7F7F7", zorder=0)

    ax.set_title("Both fixes are needed to turn elision into speedup")
    fig.text(0.5, -0.11,
             "AITER unified_attention 2D, MI355X, Qwen3-8B bf16, RULER 32K "
             "(13 tasks x 2 repeats), $\\lambda$ = 0.02878; the floor column "
             "is $\\lambda$ = 1e-9, where nothing is skipped",
             ha="center", fontsize=8.5, color="#666666")
    save(fig, "triton/ablation-by-layer.png")


# ======================================================== 7. final results
def fig_final_models():
    models = ["Qwen3-8B\n32q/8kv, 36 L", "Qwen3-32B\n64q/8kv, 64 L",
              "Llama-3.1-8B\n32q/8kv, 32 L"]
    elision = [45.0, 50.3, 50.9]
    speedup = [1.2433, 1.2395, 1.2564]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(3)
    ax.bar(x, elision, width=0.5, color=GREY, zorder=2, label="tile elision")
    ax.set_ylabel("tile elision (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(x, models, fontsize=9)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    for xi, e in zip(x, elision):
        ax.annotate(f"{e:.1f}%", (xi, e), xytext=(0, 4), fontsize=8.8,
                    textcoords="offset points", ha="center", color=DARK)

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, speedup, "o", color=RED, ms=10, zorder=5)
    ax2.axhline(1.0, color=RED, ls="--", lw=1.0, alpha=0.6)
    ax2.set_ylim(0.9, 1.45)
    ax2.set_ylabel("attention-kernel speedup vs dense (x)", color=RED)
    ax2.tick_params(axis="y", colors=RED)
    ax2.spines["right"].set_color(RED)
    for xi, s in zip(x, speedup):
        ax2.annotate(f"{s:.3f}x", (xi, s), xytext=(0, 11), fontsize=9.5,
                     textcoords="offset points", ha="center", color=RED,
                     fontweight="bold")

    ax.set_title("Kernel-level result with both optimizations, all layers")
    fig.text(0.5, -0.10,
             "AITER unified_attention 2D, MI355X (gfx950), bf16, RULER 32K, "
             "20 prompts x 13 tasks per model [E4].\nAttention-kernel time "
             "summed over layers, not end-to-end model time.",
             ha="center", fontsize=8.3, color="#666666")
    save(fig, "triton/final-models.png")


# ============================================================ 8. accuracy
def fig_accuracy():
    models = ["Qwen3-8B\n45.0% elision", "Qwen3-32B\n50.3% elision",
              "Llama-3.1-8B\n50.9% elision"]
    dense = [91.22, 93.49, 91.69]
    blasst = [91.51, 93.55, 91.69]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(3)
    w = 0.33
    b1 = ax.bar(x - w / 2, dense, w, label="dense (threshold 0)", color=GREY,
                zorder=2)
    b2 = ax.bar(x + w / 2, blasst, w, label="BLASST", color=RED, zorder=2)
    for bs in (b1, b2):
        for b in bs:
            ax.annotate(f"{b.get_height():.2f}",
                        (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8.8, color=DARK)
    ax.set_xticks(x, models, fontsize=9)
    ax.set_ylim(80, 100)
    ax.set_ylabel("RULER score (%)")
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Accuracy through ATOM: no detectable change")
    fig.text(0.5, -0.10,
             "MI355X, ATOM engine with ATOM_USE_UNIFIED_ATTN=1, prefix caching "
             "off, greedy decoding, RULER 32K, 13 tasks x 50 prompts.\n",
             ha="center", fontsize=8.5, color="#666666")
    save(fig, "atom/accuracy.png")


# ================================================= 8. Gluon head imbalance
def fig_gluon_head_imbalance():
    """Per-head elision spread on the Gluon path.

    Transcribed from the per-head elision measurement on MI350X
    (Qwen3-8B, ctx=32768, skip_softmax_threshold=0.03).
    """
    # niah_single_1, 36 layers, 32 query heads each
    lo = [0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.2, 0.0, 17.2, 8.2,
          0.0, 0.0, 6.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 0.0, 0.1,
          0.0, 0.0, 6.0, 1.8, 1.7, 0.0, 0.0, 0.8, 28.8, 0.0, 0.0, 0.1]
    mid = [9.9, 4.8, 17.3, 49.4, 78.5, 67.4, 36.8, 81.6, 86.0, 65.4, 90.0,
           66.5, 62.2, 65.9, 78.2, 52.1, 58.4, 32.5, 41.0, 49.0, 28.3, 44.4,
           45.3, 59.3, 63.5, 79.2, 78.4, 82.5, 74.6, 75.2, 86.9, 75.4, 85.1,
           77.9, 63.4, 67.9]
    hi = [35.2, 36.1, 62.6, 97.9, 98.5, 96.1, 90.2, 98.0, 98.6, 98.7, 98.2,
          97.7, 97.1, 97.6, 97.6, 96.7, 98.4, 88.3, 92.3, 95.4, 91.2, 94.9,
          94.6, 93.4, 95.3, 95.1, 95.9, 95.8, 95.1, 95.8, 96.1, 96.3, 95.3,
          96.0, 94.8, 98.0]

    tasks = ["niah_single_1", "qa_2", "qa_1", "vt", "fwe", "niah_multivalue",
             "niah_single_2", "niah_single_3", "niah_multikey_1",
             "niah_multiquery", "niah_multikey_3", "cwe", "niah_multikey_2"]
    t_mean = [60.6, 59.7, 57.6, 57.3, 56.7, 54.6, 54.6, 54.4, 54.3, 54.2,
              53.1, 49.4, 44.9]
    t_worst = [2.0, 15.2, 14.9, 1.1, 0.4, 7.6, 7.7, 7.5, 7.5, 7.4, 1.0,
               0.8, 0.1]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(10.4, 3.9),
                                   gridspec_kw={"width_ratios": [1.35, 1],
                                                "wspace": 0.52})

    x = np.arange(36)
    axa.fill_between(x, lo, hi, color=LIGHT, zorder=1,
                     label="slowest to fastest head")
    axa.plot(x, mid, color=BLUE, lw=1.6, zorder=3, label="average head")
    axa.plot(x, lo, color=RED, lw=1.6, zorder=4, label="least-sparse head")
    axa.annotate("layer 30: 86.9% on average,\nand one head elides nothing",
                 xy=(30, 0.5), xytext=(13.5, 20), fontsize=8.4, color=RED,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none",
                           alpha=0.9),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))
    axa.set_xlabel("layer")
    axa.set_ylabel("tile elision (%)")
    axa.set_xlim(-0.5, 35.5)
    axa.set_ylim(0, 120)
    axa.set_yticks(np.arange(0, 101, 20))
    axa.yaxis.grid(True, zorder=0)
    axa.set_axisbelow(True)
    axa.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3,
               fontsize=8.2, frameon=True, facecolor="white",
               edgecolor="none", framealpha=0.92)
    axa.set_title("(a) niah_single_1: the spread is inside each layer",
                  fontsize=10.5)

    y = np.arange(len(tasks))[::-1]
    axb.barh(y + 0.19, t_mean, height=0.36, color=BLUE, zorder=2,
             label="average head")
    axb.barh(y - 0.19, t_worst, height=0.36, color=RED, zorder=2,
             label="least-sparse head")
    for yi, w in zip(y, t_worst):
        axb.annotate(f"{w:.1f}", (w, yi - 0.19), xytext=(3, 0), fontsize=7.2,
                     textcoords="offset points", va="center", color=RED)
    axb.set_yticks(y, tasks, fontsize=7.8)
    axb.set_xlabel("tile elision (%)")
    axb.set_xlim(0, 108)
    axb.xaxis.grid(True, zorder=0)
    axb.set_axisbelow(True)
    axb.legend(loc="lower right", fontsize=8.4)
    axb.set_title("(b) every task, same picture", fontsize=10.5)

    fig.text(0.5, -0.07,
             "MI350X, Qwen3-8B, RULER 32K, skip_softmax_threshold=0.03, "
             "36 layers x 32 query heads.\nAcross all 13 tasks the "
             "least-sparse head elides 5.6%, about a tenth of the average.",
             ha="center", fontsize=8.5, color="#666666")
    save(fig, "gluon/head-imbalance.png")


# ================================================= 9. Gluon optimisation path
def fig_gluon_optimizations():
    """What each Gluon-path change was worth.

    From one run of one kernel revision (Qwen3-8B, ctx=32768,
    threshold=0.03, MI350X, 13 RULER tasks), measured by driving the kernel
    directly so the schedule can be set independently of the threshold,
    which the shipped entry point ties together. Earlier versions of this
    figure took the pinned-schedule bars from a kernel that still had the
    softmax-update bug and the per-row vote rule, and the counter bar from
    a later one, so the bars were not comparable.

    A static-head-rotation bar was dropped with those: rotation is not in
    the shipped kernel and cannot be measured alongside the rest.

    Bars run counter-then-defer, which is not development order. Deferring
    first costs time (1.026x -> 1.004x, measured) because its gain lands on
    heads that are already idle, so the useful ordering is the one shown.
    """
    labels = ["port of the skip rule",
              "+ shared atomic counter",
              "+ deferred value load"]
    vals = [1.026, 1.159, 1.275]
    cols = [GREY, TEAL, RED]

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, height=0.56, color=cols, zorder=2)
    ax.axvline(1.0, color=DARK, ls="--", lw=1.2, zorder=3)
    ax.text(1.012, y[-1] - 0.52, "dense", fontsize=8.6, color=DARK)
    for yi, v in zip(y, vals):
        ax.annotate(f"{v:.3f}x", (v, yi), xytext=(5, 0), fontsize=9.4,
                    textcoords="offset points", va="center", color=DARK)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlabel("attention-kernel speedup over dense")
    ax.set_xlim(0, 1.40)
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("Attention-kernel speedup after each change", fontsize=11)
    fig.text(0.5, -0.10,
             "MI350X, Qwen3-8B, RULER 32K, skip_softmax_threshold=0.03, "
             "55.2% mean tile elision throughout.\nAll three bars are one run "
             "of one kernel: attention-kernel time summed over layers, "
             "against dense measured in the same run.",
             ha="center", fontsize=8.5, color="#666666")
    save(fig, "gluon/optimizations.png")


if __name__ == "__main__":
    fig_skip_rule()
    fig_port_baseline()
    # fig_gqa_packing()  # section cut to a short paragraph; figure no longer used
    fig_chiplet_imbalance()
    fig_scheduling_factorial()
    fig_ablation()
    fig_final_models()
    fig_accuracy()
    fig_gluon_head_imbalance()
    fig_gluon_optimizations()
    print("done")

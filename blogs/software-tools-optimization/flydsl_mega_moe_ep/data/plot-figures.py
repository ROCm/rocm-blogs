"""Regenerate Figures 2-6 from the CSV files in this folder. Requires matplotlib."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT.parent / "images"

INK = "#152a3c"
MUTED = "#586b7b"
TICKS = "#64748b"
GRID = "#e5ebf0"
BAND = "#f4f7fb"
BASELINE = "#94a3b8"
FUSED = "#2563eb"
FUSED_TEXT = "#1d4ed8"
LIGHT_BLUE = "#93c5fd"
NAVY = "#173963"
TESTING = "Testing by AMD as of 2026-12-07. Test system and software are listed in the Disclaimers."

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": "#465a6b",
        "savefig.facecolor": "white",
    }
)


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def positive(row, key):
    value = float(row[key])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be finite and positive in {row}")
    return value


def quoted_speedup(row, slow_key, fast_key):
    """Return the speedup quoted in the blog after checking it against the latencies."""
    quoted = positive(row, "speedup")
    ratio = positive(row, slow_key) / positive(row, fast_key)
    if abs(ratio - quoted) > 0.006:
        raise ValueError(f"Speedup {quoted} does not match {ratio:.4f} in {row}")
    return quoted


def pick(rows, **match):
    found = [row for row in rows if all(row[k] == str(v) for k, v in match.items())]
    if len(found) != 1:
        raise ValueError(f"Expected one row for {match}, found {len(found)}")
    return found[0]


def layout(fig, left, right, top, bottom, **spacing):
    """Margins in inches, so that figures of different heights share one header style."""
    width, height = fig.get_size_inches()
    fig.subplots_adjust(
        left=left / width,
        right=1 - right / width,
        top=1 - top / height,
        bottom=bottom / height,
        **spacing,
    )


def header(fig, title, subtitle):
    height = fig.get_figheight()
    fig.text(0.045, 1 - 0.3 / height, title, fontsize=21, weight="bold", va="top")
    fig.text(0.045, 1 - 0.75 / height, subtitle, fontsize=11, color=MUTED, va="top")


def legend(fig, handles, ncol):
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.04, 1 - 1.05 / fig.get_figheight()),
        ncol=ncol,
        frameon=False,
        fontsize=10.5,
    )


def footer(fig, *lines):
    height = fig.get_figheight()
    for index, line in enumerate(reversed(lines)):
        fig.text(0.045, (0.16 + 0.23 * index) / height, line, fontsize=9.5, color=MUTED)


def clean(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, colors=TICKS)


def route_threshold():
    rows = read("route-threshold.csv")
    sizes = [416, 448, 480, 512]
    panels = [
        ("A4W4", "routed", "A4W4 · routed experts"),
        ("A4W4", "shared_in", "A4W4 · with the shared expert"),
        ("A8W4", "routed", "A8W4 · routed experts"),
        ("A8W4", "shared_in", "A8W4 · with the shared expert"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), sharex=True, sharey=True)
    for ax, (quant, case, title) in zip(axes.flat, panels):
        selected = [pick(rows, rows_per_rank=n, quant=quant, case=case) for n in sizes]
        small = [positive(row, "small_input_us") for row in selected]
        large = [positive(row, "large_input_us") for row in selected]
        if not all(fast < slow for slow, fast in zip(small, large)):
            raise ValueError("Expected the large-input kernel to be faster at every size")
        ax.fill_between(sizes, large, small, color=FUSED, alpha=0.07, linewidth=0, zorder=1)
        ax.plot(sizes, small, color=BASELINE, marker="o", linewidth=2.2, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.plot(sizes, large, color=FUSED, marker="o", linewidth=2.8, markersize=7.5,
                markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        for n, slow, fast in zip(sizes, small, large):
            ax.text(n, slow + 5, f"{slow:.1f}", ha="center", va="bottom", fontsize=9.5, color="#475569")
            ax.text(n, fast - 5, f"{fast:.1f}", ha="center", va="top", fontsize=9.5, color=FUSED_TEXT, weight="bold")
        ax.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=8)
        clean(ax, "y")
    axes[0][0].set_xlim(400, 528)
    axes[0][0].set_xticks(sizes)
    axes[0][0].set_ylim(195, 325)
    axes[0][0].set_yticks([200, 250, 300])
    for ax in axes[1]:
        ax.set_xlabel("Rows per rank", fontsize=10.5, labelpad=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("µs per layer", fontsize=10.5, labelpad=8)
    header(
        fig,
        "Small-input and large-input kernels on the same calls",
        "DeepSeek-V4.1-Flash · EP8 · 392 experts (EPLB) · uniform routing · µs per layer, single runs · lower is better",
    )
    legend(
        fig,
        [
            Line2D([0], [0], color=BASELINE, marker="o", linewidth=2.2, markeredgecolor="white",
                   markeredgewidth=1.5, label="Small-input kernel"),
            Line2D([0], [0], color=FUSED, marker="o", linewidth=2.8, markeredgecolor="white",
                   markeredgewidth=1.5, label="Large-input kernel"),
        ],
        ncol=2,
    )
    footer(
        fig,
        "The route plan switches to the large-input kernel from 409 rows per rank, also for EPLB layouts.",
        TESTING,
    )
    layout(fig, left=0.95, right=0.3, top=1.75, bottom=1.05, hspace=0.32, wspace=0.08)
    fig.savefig(IMAGES / "megamoe-route-threshold.png", dpi=200)
    plt.close(fig)


def decode():
    rows = read("decode-ep8.csv")
    groups = [(routing, quant) for routing in ("recorded", "uniform") for quant in ("A8W4", "A4W4")]
    sizes = [384, 630, 720]
    slots, bands = [], []
    y = 0.0
    for index, (routing, quant) in enumerate(groups):
        if index:
            y -= 1.6 if routing == groups[index - 1][0] else 2.0
        group_y = [y - i for i in range(len(sizes))]
        slots += [(routing, quant, n, row_y) for n, row_y in zip(sizes, group_y)]
        bands.append((routing, quant, group_y[0] + 0.5, group_y[-1] - 0.5))
        y = group_y[-1]

    panels = {
        "routed": ("Routed experts only", "Staged", "Fused"),
        "shared_in": (
            "With the shared expert",
            "Staged + dense shared expert",
            "Fused, shared expert in the kernel",
        ),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 10.6), sharey=True)
    for ax, case in zip(axes, panels):
        title, base_label, fused_label = panels[case]
        for _, _, top, bottom in bands:
            ax.axhspan(bottom, top, color=BAND, zorder=0)
        for routing, quant, n, row_y in slots:
            row = pick(rows, case=case, routing=routing, quant=quant, rows_per_rank=n)
            base = positive(row, "baseline_us")
            fused = positive(row, "fused_us")
            speedup = quoted_speedup(row, "baseline_us", "fused_us")
            ax.barh(row_y + 0.19, base, height=0.36, color=BASELINE, zorder=2)
            ax.barh(row_y - 0.19, fused, height=0.36, color=FUSED, zorder=2)
            ax.text(base + 12, row_y + 0.19, f"{base:.1f}", va="center", fontsize=9.5, color=MUTED)
            ax.text(
                fused + 12,
                row_y - 0.19,
                f"{fused:.1f} · {speedup:.2f}×",
                va="center",
                fontsize=9.5,
                weight="bold",
                color=FUSED_TEXT,
            )
        ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=40)
        ax.legend(
            handles=[Patch(color=BASELINE, label=base_label), Patch(color=FUSED, label=fused_label)],
            loc="lower left",
            bbox_to_anchor=(0, 1.0),
            frameon=False,
            fontsize=9.5,
            borderaxespad=0.3,
            handlelength=1.2,
        )
        ax.set_xlim(0, 1100)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_xlabel("µs per layer · lower is better", fontsize=10.5, labelpad=8)
        clean(ax, "x")
    axes[0].set_yticks([row_y for *_, row_y in slots], [f"{n} rows" for _, _, n, _ in slots], fontsize=10)
    axes[0].set_ylim(slots[-1][3] - 0.75, 0.75)
    width_in = fig.get_figwidth()
    for routing, quant, top, bottom in bands:
        axes[0].text(
            -1.25 / (width_in * 0.39),
            (top + bottom) / 2,
            f"{routing.capitalize()}\n{quant}",
            transform=axes[0].get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=10.5,
            weight="bold",
            linespacing=1.4,
        )
    header(
        fig,
        "Decode latency per MoE layer",
        "DeepSeek-V4.1-Flash · EP8 · capacity 1024 rows per rank · µs per layer, mean of two rounds · lower is better",
    )
    footer(
        fig,
        "Recorded: routing replayed from a serving run, 40 MoE layers back to back. Uniform: uniform routing at the same sizes.",
        TESTING,
    )
    layout(fig, left=1.95, right=0.25, top=2.0, bottom=1.15, wspace=0.07)
    fig.savefig(IMAGES / "megamoe-decode-ep8.png", dpi=200)
    plt.close(fig)


def prefill():
    rows = read("prefill-ep4.csv")
    sizes = [2048, 4096, 8192, 16384, 32768]
    routings = [("uniform", "Uniform"), ("hot experts", "Hot experts"), ("zipf 1.0", "Zipf 1.0")]
    norm = Normalize(1.5, 2.5)
    white_text_at = 2.2
    cmap = LinearSegmentedColormap.from_list(
        "speedup",
        [(0.0, "#f0fdf4"), (0.5, "#8edba7"), (norm(white_text_at), "#15803d"), (1.0, "#06462c")],
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 7.0))
    for ax, quant in zip(axes, ("A8W4", "A4W4")):
        for i, n in enumerate(sizes):
            for j, (routing, _) in enumerate(routings):
                row = pick(rows, quant=quant, rows_per_rank=n, routing=routing)
                staged = positive(row, "staged_ms")
                fused = positive(row, "fused_ms")
                speedup = quoted_speedup(row, "staged_ms", "fused_ms")
                ax.add_patch(Rectangle((j + 0.03, i + 0.04), 0.94, 0.92, facecolor=cmap(norm(speedup))))
                ink = "white" if speedup >= white_text_at else INK
                ax.text(j + 0.5, i + 0.4, f"{speedup:.2f}×", ha="center", va="center", fontsize=15, weight="bold", color=ink)
                ax.text(j + 0.5, i + 0.72, f"{staged:.3f} → {fused:.3f} ms", ha="center", va="center", fontsize=8.8, color=ink)
        ax.set_xlim(0, 3)
        ax.set_ylim(len(sizes), 0)
        ax.set_xticks([0.5, 1.5, 2.5], [label for _, label in routings], fontsize=11)
        ax.xaxis.set_ticks_position("top")
        ax.set_yticks([i + 0.5 for i in range(len(sizes))], [f"{n:,}" for n in sizes], fontsize=11)
        ax.set_title(quant, loc="left", fontsize=14, weight="bold", pad=30)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, colors=TICKS)
    axes[0].set_ylabel("Rows per rank", fontsize=10.5, labelpad=8)
    header(
        fig,
        "Prefill latency across sizes and routings",
        "DeepSeek-V4.1-Flash · EP4 · ms per layer call incl. quantization, mean of two rounds · cell: speedup, staged → fused",
    )
    footer(
        fig,
        "Hot experts: 4 hot experts chosen with probability 0.75, balanced across ranks. Zipf: exponent 1.0. Capacity equals the row count.",
        TESTING,
    )
    layout(fig, left=1.2, right=0.3, top=1.75, bottom=0.8, wspace=0.14)
    fig.savefig(IMAGES / "megamoe-prefill-ep4.png", dpi=200)
    plt.close(fig)


def prefill_recorded():
    rows = read("prefill-ep4.csv")
    fig, ax = plt.subplots(figsize=(10.8, 4.6))
    for center, quant in zip((2.0, 0.0), ("A8W4", "A4W4")):
        row = pick(rows, quant=quant, rows_per_rank=16384, routing="recorded")
        staged = positive(row, "staged_ms")
        fused = positive(row, "fused_ms")
        speedup = quoted_speedup(row, "staged_ms", "fused_ms")
        ax.axhspan(center - 0.85, center + 0.85, color=BAND, zorder=0)
        ax.barh(center + 0.3, staged, height=0.5, color=BASELINE, zorder=2)
        ax.barh(center - 0.3, fused, height=0.5, color=FUSED, zorder=2)
        ax.text(staged + 0.15, center + 0.3, f"{staged:.3f} ms", va="center", fontsize=11, color=MUTED)
        ax.text(fused + 0.15, center - 0.3, f"{fused:.3f} ms · {speedup:.2f}×", va="center", fontsize=11, weight="bold",
                color=FUSED_TEXT)
    ax.set_yticks([2.0, 0.0], ["A8W4", "A4W4"], fontsize=12)
    ax.set_ylim(-1.0, 3.0)
    ax.set_xlim(0, 12.5)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_xlabel("ms per layer · lower is better", fontsize=10.5, labelpad=8)
    clean(ax, "x")
    header(
        fig,
        "Prefill with recorded routing",
        "DeepSeek-V4.1-Flash · EP4 · 16,384 rows per rank · ms per layer, mean of 40 layer cases, two rounds",
    )
    legend(fig, [Patch(color=BASELINE, label="Staged"), Patch(color=FUSED, label="Fused")], ncol=2)
    footer(
        fig,
        "Routing recorded from a serving run: 2 steps × 20 MoE layers, each layer timed on its own.",
        TESTING,
    )
    layout(fig, left=0.95, right=0.3, top=1.55, bottom=1.15)
    fig.savefig(IMAGES / "megamoe-prefill-recorded.png", dpi=200)
    plt.close(fig)


def breakdown():
    rows = sorted(read("busiest-rank-breakdown.csv"), key=lambda row: int(row["order"]))
    values = [positive(row, "us") for row in rows]
    total = sum(values)
    if abs(total - 412.2) > 0.05:
        raise ValueError(f"Phases should add up to 412.2 us, got {total:.1f}")
    for row, value in zip(rows, values):
        if round(100 * value / total) != int(row["share_pct"]):
            raise ValueError(f"Share does not match the time in {row}")
    palette = {
        "launch and plan": (BASELINE, "Launch gate and plan"),
        "communication": ("#089bd8", "Dispatch"),
        "shared expert": ("#5767a5", "Shared expert"),
        "per-unit work": (LIGHT_BLUE, "Per-unit work"),
        "K loop": (FUSED, "K loops"),
        "combine": (NAVY, "Combine"),
    }
    fig, ax = plt.subplots(figsize=(10.8, 7.0))
    ys = list(range(len(rows) - 1, -1, -1))
    for y, row, value in zip(ys, rows, values):
        strong = row["category"] == "K loop"
        ax.barh(y, value, height=0.64, color=palette[row["category"]][0], zorder=2)
        ax.text(
            value + 2,
            y,
            f"{value:.1f} µs · {row['share_pct']}%",
            va="center",
            fontsize=10.5,
            weight="bold" if strong else "normal",
            color=FUSED_TEXT if strong else "#334155",
        )
    ax.set_yticks(ys, [row["phase"] for row in rows], fontsize=11)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(0, 172)
    ax.set_xticks([0, 25, 50, 75, 100, 125, 150])
    ax.set_xlabel("µs per workgroup", fontsize=10.5, labelpad=8)
    clean(ax, "x")
    k_loops = sum(value for row, value in zip(rows, values) if row["category"] == "K loop")
    header(
        fig,
        "Where the busiest rank's time goes",
        "A8W4 · 630 rows per rank · recorded routing · shared expert in the kernel · hottest layer · instruction traces",
    )
    legend(fig, [Patch(color=color, label=label) for color, label in palette.values()], ncol=6)
    footer(
        fig,
        f"Total {total:.1f} µs per workgroup; the two K loops take {k_loops:.1f} µs ({100 * k_loops / total:.0f}%). "
        "Per-unit work is claim, row wait, prologue, epilogue and close.",
        TESTING,
    )
    layout(fig, left=2.75, right=0.3, top=1.6, bottom=1.15)
    fig.savefig(IMAGES / "megamoe-busiest-rank-time.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    IMAGES.mkdir(exist_ok=True)
    route_threshold()
    decode()
    prefill()
    prefill_recorded()
    breakdown()

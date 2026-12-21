"""Matplotlib figures for the published single-host comparisons."""

from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

INK = "#192f42"
COLORS = ("#00766b", "#bd5709", "#4b54ac")
MARKERS = ("o", "s", "^")


def canvas(title, subtitle, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(11, 5.5 if panels == 1 else 4.9), squeeze=False)
    fig.subplots_adjust(left=.155 if panels == 1 else .08, right=.966, top=.76 if panels == 1 else .69,
                        bottom=.14, wspace=.20)
    fig.text(.032, .91, title, fontsize=17, weight="bold", color=INK)
    fig.text(.033, .845, subtitle, fontsize=11, color="#475863")
    for ax in axes[0]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors=INK, labelsize=10)
        ax.set_axisbelow(True)
    return fig, axes[0]


def finish(fig, ax, path):
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.986, .966),
               ncol=3, frameon=False, labelcolor=INK, columnspacing=1.3, handletextpad=.45)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def engines(path, labels, chart):
    fig, (ax,) = canvas("Query latency on one T4",
                        "Host input to host results   /   Four CPU cores   /   30 rounds   /   Lower is faster")
    ax.set_xscale("log")
    ax.set_xlim(.45, max(max(row) for row in chart.values()) * 1.55)
    ax.set_xticks([x for x in (.5, 1, 2, 5, 10, 20, 50, 100) if x < ax.get_xlim()[1]])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax.set_xlabel("Median milliseconds  ·  log scale", labelpad=8, color=INK)
    ax.set_yticks(range(len(labels)), labels.values())
    ax.set_ylim(len(labels) - .5, -.5)
    ax.grid(axis="x", color="#dbe3ed")
    for j, name in enumerate(("WarpDB", "DuckDB", "cuDF")):
        points = [chart[key][j] for key in labels]
        y = [i + .20 * (j - 1) for i in range(len(labels))]
        ax.scatter(points, y, s=44, marker=MARKERS[j], color=COLORS[j], label=name)
        for value, row in zip(points, y):
            ax.annotate(f"{value:.2f}", (value, row), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=COLORS[j], weight="bold")
    finish(fig, ax, path)


def scaling(path, model, sizes, values):
    fig, axes = canvas("Scaling on one host",
                       f"{model}   /   CUDA Graph replay   /   30 rounds   /   Higher is faster", 2)
    modes = (("pinned", "Host input"), ("resident", "Resident"), ("grouped", "Grouped resident"))
    peak = 1
    for n, ax in zip((1, 8), axes):
        ax.set_title(f"{n << 20:,} trades", loc="left", color=INK, weight="bold", fontsize=12, pad=11)
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_xlabel("Active GPUs", labelpad=8, color=INK)
        ax.grid(axis="y", color="#dbe3ed")
        ax.axhline(1, color="#76889c", lw=1, ls="--")
        for j, (mode, name) in enumerate(modes):
            # Normalize within a placement so the transfer cost of a host
            # query can never be credited as parallel GPU acceleration.
            times = [median(values[f"{n}/{r}/{mode}"]) for r in sizes]
            speed = [times[0] / t for t in times]
            peak = max(peak, max(speed))
            ax.plot(range(len(sizes)), speed, marker=MARKERS[j], color=COLORS[j], lw=2.3, label=name)
    for ax in axes:
        ax.set_ylim(0, peak * 1.12)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    axes[0].set_ylabel("Speedup vs. one GPU (×)", color=INK, labelpad=8)
    finish(fig, axes[0], path)


def placement(path, model, sizes, values):
    fig, axes = canvas("Latency by GPU count",
                       f"{model}   /   8,388,608 trades   /   30 rounds   /   Lower is faster", 3)
    fig.subplots_adjust(wspace=.28)
    for ax, (mode, title) in zip(axes, (("pinned", "Host input"), ("resident", "Resident"),
                                         ("grouped", "Grouped resident"))):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=10)
        ax.grid(axis="y", color="#dbe3ed")
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_xlabel("Active GPUs", color=INK, labelpad=8)
        data = []
        for index, (prefix, label) in enumerate((("", "Replicated labels"), ("symbol-", "Partitioned labels"))):
            series = [1000 * median(values[f"8/{r}/{prefix}{mode}"]) for r in sizes]
            ax.plot(range(len(sizes)), series, color=COLORS[index], marker=MARKERS[index],
                    linestyle="--" if index else "-", label=label, linewidth=2.1)
            data.extend((ms, x, index) for x, ms in enumerate(series))
        # Show the minimum of the observed medians for this placement.
        # Vary the upper limit so the resident timings stay legible.
        best, x, index = min(data)
        ax.set_xlim(-.18, len(sizes) - .80)
        ax.set_ylim(0, 1.13 * max(data)[0])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.annotate(f"{best:.1f} µs", (x, best), xytext=(0, -22), textcoords="offset points",
                    ha="right" if x == len(sizes) - 1 else "center", color=COLORS[index],
                    fontsize=10, weight="bold")
    axes[0].set_ylabel("Median latency (µs)", labelpad=6, color=INK)
    finish(fig, axes[0], path)

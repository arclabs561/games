"""Render all P11 timing samples and schedule medians."""

import argparse
import json
from pathlib import Path

import matplotlib.style
from matplotlib.figure import Figure


def draw(report):
    fig = Figure(figsize=(10, 5), facecolor="#102b2b")
    ax = fig.add_axes((0.105, 0.19, 0.85, 0.56), facecolor="#102b2b")
    fig.text(
        0.065,
        0.88,
        "Tower singles   /   Worker throughput",
        color="#fff6d3",
        weight="bold",
        size=19,
    )
    fig.text(
        0.065,
        0.81,
        "3,944 identical battles per pass   •   Dots show individual runs, bars show medians",
        color="#c1dcd3",
        size=11,
    )
    for i, (schedule, name, color) in enumerate(
        [
            ("static", "Fixed partitions", "#92b8ed"),
            ("16", "Queue · 16 games", "#81e9b4"),
            ("32", "Queue · 32 games", "#ffc57c"),
        ]
    ):
        data = [c for c in report["choices"] if c["schedule"] == schedule]
        for j, c in enumerate(data):
            x = j + (i - 1) * 0.25
            ax.bar(x, c["median"], width=0.22, color=color, label=name if not j else None)
            ax.scatter(
                [x - 0.045, x, x + 0.045],
                c["rates"],
                s=32,
                color="#102b2b",
                edgecolor="white",
                zorder=4,
            )
            ax.text(
                x, max(c["rates"]) + 80, f"{c['median']:,.0f}", color=color, ha="center", size=10
            )
    ax.set_ylim(0, 2800)
    ax.set_xticks([0, 1, 2], ["12 workers", "14 workers", "16 workers"])
    ax.tick_params(colors="#eef6de", length=0, pad=8)
    ax.set_ylabel("Battles per second", color="#eef6de", labelpad=9)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#325352")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, labelcolor="#eef6de"
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with matplotlib.style.context("default"):
        draw(json.loads(args.report.read_text())).savefig(args.output, dpi=140)

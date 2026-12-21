"""Render all P11 timing samples and schedule medians."""

import argparse
import json
from pathlib import Path

import matplotlib.style

from pokemon.frontier_style import CREAM, GREEN, INK, ORANGE, VIOLET, Screen


def draw(report):
    screen = Screen("WORKER SPEED", "TOWER   /   TIMING PILOT", 630)
    screen.text(
        26,
        96,
        "3,944 battles per pass     /     Bars show medians. Dots show the three runs.",
        12,
        CREAM,
    )
    screen.panel(18, 123, 1164, 482)
    ax = screen.chart(125, 161, 1000, 352)
    for i, (schedule, name, color) in enumerate(
        [
            ("static", "Fixed partitions", VIOLET),
            ("16", "Queue · 16 games", GREEN),
            ("32", "Queue · 32 games", ORANGE),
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
                color=INK,
                edgecolor="white",
                zorder=4,
            )
            ax.text(
                x, max(c["rates"]) + 80, f"{c['median']:,.0f}", color=color, ha="center", size=10
            )
    ax.set_ylim(0, 2800)
    ax.set_xticks([0, 1, 2], ["12 workers", "14 workers", "16 workers"])
    ax.tick_params(colors=INK, length=0, pad=8)
    ax.set_ylabel("Battles per second", color=INK, labelpad=9)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, labelcolor=INK
    )
    return screen.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with matplotlib.style.context("default"):
        draw(json.loads(args.report.read_text())).savefig(args.output, dpi=140)

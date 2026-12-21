"""Plot P11 throughput and unresolved battles over completed selection windows."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.style
from matplotlib.figure import Figure

from pokemon.scale_audit import ARMS, verify


def series(report, log):
    times = {}
    for line in log.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[1].isdigit():
            step = int(fields[1])
            verify(step not in times and int(fields[2]) == 7888 * step, "unexpected log record")
            times[step] = datetime.fromisoformat(fields[0]).timestamp()
        elif fields[1:2] == ["pid"] and not times:
            times[0] = datetime.fromisoformat(fields[0]).timestamp()
        if report["steps"] in times:
            break
    values = []
    for row in report["windows"]:
        a, b = (row["arms"][k] for k in ARMS)
        games = a["games"] + b["games"]
        seconds = times[row["end"]] - times[row["start"] - 1]
        values.append(
            (
                row["end"],
                games / seconds,
                (a["decisions"] + b["decisions"]) / games,
                100 * a["caps"] / a["games"],
                100 * b["caps"] / b["games"],
            )
        )
    return values


def draw(report, log):
    x, speed, length, ea, base = zip(*series(report, log), strict=True)
    bg = "#102b2b"
    light = "#fff5ca"
    green = "#67e5ba"
    orange = "#ffa76b"
    fig = Figure(figsize=(12, 7), facecolor=bg)
    fig.text(
        0.055,
        0.92,
        "Tower singles   /   Where does the time go?",
        size=20,
        weight="bold",
        color=light,
    )
    fig.text(
        0.055,
        0.865,
        f"{report['steps'] * 7888:,} selection battles   •   Each point covers up to 100 paired generations   •   Seed changes every 1,000",
        color="#d0e7de",
        size=11,
    )
    for i, (title, y, color) in enumerate(
        [
            ("Battles / s", speed, green),
            ("Decisions per battle", length, light),
            ("100-turn cutoff (%)", base, orange),
        ]
    ):
        bottom = 0.627 - 0.251 * i
        ax = fig.add_axes((0.228, bottom, 0.714, 0.179), facecolor=bg)
        fig.text(0.045, bottom + 0.09, title, color=light, size=12, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#d0e7de", length=0, pad=5, labelsize=9, labelbottom=i == 2)
        ax.set_xticks(x)
        ax.grid(axis="y", color="#325352")
        ax.plot(x, y, color=color, lw=2, marker="o", ms=4)
        for j in range(1000, max(x), 1000):
            ax.axvline(j, color="#83a59a", ls="--")
        if i == 2:
            ax.plot(x, ea, color=green, lw=2, marker="o", ms=4)
            ax.set_ylim(bottom=-0.1)
            fig.text(0.045, bottom + 0.047, "Baseline EA", color=orange, size=10)
            fig.text(0.045, bottom + 0.014, "Enhanced EA", color=green, size=10)
    fig.text(
        0.045,
        0.036,
        "Decisions include replacements. Cutoffs count as non-wins.",
        size=10,
        color="#d0e7de",
    )
    fig.text(0.708, 0.036, "Completed paired generations", size=10, color=light)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "log", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with matplotlib.style.context("default"):
        draw(json.loads(args.report.read_bytes()), args.log.read_text()).savefig(
            args.output, dpi=120
        )

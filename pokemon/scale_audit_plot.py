"""Plot P11 throughput and unresolved battles over completed selection windows."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.style

from pokemon.frontier_style import CREAM, GREEN, INK, MINT, ORANGE, VIOLET, Screen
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
    screen = Screen("BATTLE AUDIT", f"{report['steps'] * 7888:,} SELECTION BATTLES", 800)
    screen.text(
        24,
        96,
        "Up to 100 paired generations per point   /   Dashed lines separate seeds",
        12,
        CREAM,
    )
    for i, (title, y, color) in enumerate(
        [("SPEED", speed, GREEN), ("LENGTH", length, VIOLET), ("CUTOFF", base, ORANGE)]
    ):
        top = 124 + i * 207
        screen.panel(18, top, 1164, 199)
        screen.pixel(48, top + 47, title, 4, INK)
        screen.text(
            48,
            top + 100,
            ("Battles per second", "Decisions per battle", "100 turns reached")[i],
            11,
        )
        ax = screen.chart(322, top + 25, 818, 129)
        ax.set_xticks(x[:: max(1, (len(x) + 13) // 14)])
        ax.plot(x, y, color=color, lw=2.4, marker="s", ms=5)
        for j in range(1000, max(x), 1000):
            ax.axvline(j, color="#637da0", ls="--")
        if i == 2:
            ax.plot(x, ea, color=GREEN, lw=2.4, marker="s", ms=5)
            ax.set_ylim(bottom=-0.1)
            ax.yaxis.set_major_formatter("{x:g}%")
            screen.text(48, top + 134, "Baseline EA", 11, ORANGE)
            screen.text(48, top + 159, "Enhanced EA", 11, GREEN)
    screen.text(24, 767, "Replacement choices count. Cutoffs score zero wins.", 11, MINT)
    screen.text(1170, 767, "Completed paired generations", 11, CREAM, "right")
    return screen.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "log", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with matplotlib.style.context("default"):
        draw(json.loads(args.report.read_bytes()), args.log.read_text()).savefig(
            args.output, dpi=120
        )

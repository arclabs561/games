"""A picture of a run: how often each line's leader beats a player from outside, cycle by cycle.

    python -m pokemon.evolve.progress RUN [PICTURE.png]

The opponent is Kakuna, a trained network that never breeds and by which no edit is judged, see `outside.py`. Every program
meets it in the same contests. The grey band is the program that the line began with, so a run that learns climbs out of it.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pokemon.evolve.ledger import rows

INK, SOFT, GRID, PAPER = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLOR, START = "#2a78d6", "#8a8984"


def points(run: Path) -> dict[str, dict]:
    """For each line, the share won by its starting program and by its leader at each check, and the last gain over the start."""
    out: dict = {}
    for x in rows(run / "outside.jsonl"):
        for name, i in x["leaders"].items():
            line = out.setdefault(name, dict(start=None, leaders=[], over=None))
            if now := x["found"].get(str(i)):
                line["leaders"].append((x["cycle"], now["won"], now["error"]))
                line["over"] = now.get("over")
            if first := x["found"].get(str(x.get("starts", {}).get(name))):
                line["start"] = first["won"], first["error"]
    return out


def draw(run: Path, file: Path) -> None:
    lines = points(run)
    if not lines:
        raise ValueError(f"{run} has not met the outside player yet")
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})  # fmt: skip
    fig, axes = plt.subplots(1, len(lines), figsize=(5.5 * len(lines), 4), sharey=True, squeeze=False, layout="constrained")  # fmt: skip
    fig.set_facecolor(PAPER)
    for ax, (name, x) in zip(axes[0], lines.items(), strict=True):
        cycles, won, error = zip(*x["leaders"], strict=True)
        if x["start"]:
            level, off = x["start"]
            ax.axhspan(level - off, level + off, color=START, alpha=0.2, lw=0)
            ax.axhline(level, color=START, lw=1.5, label="its starting program")
        ax.errorbar(cycles, won, error, fmt="o-", ms=7, lw=2, elinewidth=1.2, color=COLOR, label="its leader in that cycle")  # fmt: skip
        gain = "still its starting program" if x["start"] else "start not measured"
        if x["over"]:
            gain = "{:+.1f} ± {:.1f} points over its start".format(*x["over"])
        ax.set_title(f"{name}: {gain}", loc="left", fontsize=11)
        ax.set_xlabel("cycle")
        ax.set_xlim(-0.5, cycles[-1] + 0.5)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_facecolor(PAPER)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    # At least 20 points high, so that luck does not look like progress.
    low, high = axes[0][0].get_ylim()
    spare = max(0, 20 - (high - low)) / 2
    axes[0][0].set_ylim(max(0, low - spare), min(100, high + spare))
    axes[0][0].set_ylabel("battles won against Kakuna, %")
    axes[0][0].legend(frameon=False, loc="best")
    fig.supxlabel("Bars and band: one standard error", fontsize=9, color=SOFT)
    fig.savefig(file, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    draw(run, Path(sys.argv[2]) if len(sys.argv) > 2 else run / "progress.png")

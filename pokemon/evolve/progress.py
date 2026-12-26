"""A picture of a run: what the leaders gained for the computing time spent, and which source of edits gave it.

    python -m pokemon.evolve.progress RUN [PICTURE.png]

The gain of a leader is its win against the leader before it, in contests that no choice of edits had seen.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pokemon.evolve.ledger import rows, totals

INK, SOFT, GRID, PAPER = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def climbs(run: Path) -> dict[str, list[tuple[float, float, float]]]:
    """For each line, the hours spent on it, the points gained so far and their error, after each cycle."""
    spent: dict = {}
    for x in rows(run / "costs.jsonl"):
        k = x["cycle"], x["line"]
        spent[k] = spent.get(k, 0) + x["cpu"] / 3600
    out: dict = {}
    for x in rows(run / "log.jsonl"):
        path = out.setdefault(x["line"], [(0.0, 0.0, 0.0)])
        hours, gain, error = path[-1]
        if x["won"]:
            gain, error = gain + x["gain"], (error**2 + x["gain_error"] ** 2) ** 0.5
        path.append((hours + spent.get((x["cycle"], x["line"]), 0), gain, error))
    return out


def draw(run: Path, file: Path) -> None:
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})  # fmt: skip
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(12, 4), width_ratios=(2, 1, 1), layout="constrained"
    )
    fig.set_facecolor(PAPER)
    for (name, path), color in zip(climbs(run).items(), COLORS, strict=False):
        hours, gain, error = zip(*path, strict=True)
        a.step(hours, gain, where="post", color=color, lw=2, label=name)
        a.errorbar(hours, gain, error, fmt="o", ms=6, color=color, elinewidth=1)
    a.set(
        title="Points each player gained over its start",
        xlabel="processor hours spent on the player",
    )
    a.axhline(0, color=SOFT, lw=0.8)
    a.legend(frameon=False, loc="best")
    past = totals(run)[::-1]
    names = [f"{x['name']}\n{x['joined']} of {x['judged']} joined" for x in past]
    b.barh(
        names,
        [x["gain"] for x in past],
        0.5,
        xerr=[x["error"] for x in past],
        color=COLORS[0],
        ecolor=SOFT,
    )
    b.set(title="Points by source of edits", xlabel="points in the retest")
    c.barh(names, [x["hours"] for x in past], 0.5, color=COLORS[0])
    c.set(title="Time by source of edits", xlabel="processor hours")
    c.set_yticklabels([])
    for x in (a, b, c):
        x.set_facecolor(PAPER)
        x.set_title(x.get_title(), loc="left", fontsize=11)
        x.title.set_text("")
        x.spines[["top", "right", "left"]].set_visible(False)
        x.tick_params(length=0)
        x.grid(axis="y" if x is a else "x", color=GRID, lw=0.8)
        x.set_axisbelow(True)
    fig.savefig(file, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    draw(run, Path(sys.argv[2]) if len(sys.argv) > 2 else run / "progress.png")

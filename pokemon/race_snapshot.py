"""Show the latest completed paired Tower race, using the archived tick log."""

import argparse
import json
from pathlib import Path

import matplotlib.style
from matplotlib.figure import Figure

from pokemon.dome_figures import members, text
from pokemon.overnight import ROUNDS, Box


def paired(source):
    history = {}
    with source.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            r = json.loads(line)
            if "champion" in r:
                history.setdefault((r["seed"], r["generation"]), {})[r["arm"]] = r
    return {
        k: v
        for k, v in history.items()
        if set(v) in ({"evolution", "random"}, {"evolution", "control"})
    }


def draw(box, source, art):
    history = paired(source)
    if not history:
        raise ValueError("No paired races yet")
    s, g = max(history)
    pair = history[s, g]
    t = pair["evolution"]["champion"]
    sets = {gene[0]: box.materialize(gene)[0] for gene in t[:3]}
    info = {n: dict(box.info[n]) for n in sets}
    for gene in t[:3]:
        n = gene[0]
        info[n]["stats"] = box.materialize(gene)[1]
        info[n]["moves"] = [
            dict(
                name=m,
                type=next(
                    (a["type"] for a in box.info[n]["moves"] if a["name"] == m),
                    {
                        "Thunderbolt": "Electric",
                        "Flamethrower": "Fire",
                        "Ice Beam": "Ice",
                        "Psychic": "Psychic",
                    }.get(m),
                ),
            )
            for m in sets[n]["moves"]
        ]
    f = Figure(figsize=(13.5, 9), facecolor="#123c38")
    text(
        f,
        0.033,
        0.944,
        f"LV. 50 TOWER   /   SEED {s:02}   /   GEN {g:03}",
        20,
        "#faf7d5",
        True,
        mono=True,
    )
    text(
        f, 0.96, 0.944, f"{pair['evolution']['wins']} / {sum(ROUNDS)}", 20, "#faf7d5", True, "right"
    )
    text(
        f,
        0.033,
        0.89,
        f"Evolution   •   {t[3]} player   •   Selection results only",
        13,
        "#9ae1bc",
        True,
    )
    members(f, dict(sets=sets, details=info), list(sets), art, 0.47)
    text(f, 0.033, 0.41, "Round-four winners   /   wins in 233 games", 13, "#faf7d5", True)
    ax = f.add_axes((0.075, 0.133, 0.865, 0.216), facecolor="#123c38")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#45675c")
    ax.tick_params(length=0, pad=8, colors="#faf7d5")
    for i, (arm, col) in enumerate(
        [("evolution", "#87eabc"), ("control" if "control" in pair else "random", "#ffbf75")]
    ):
        values = [history[s, j][arm]["wins"] for j in range(1, g + 1)]
        ax.plot(range(1, g + 1), values, color=col, lw=1.8, marker="o" if g <= 30 else None, ms=4)
        text(f, 0.61 + 0.19 * i, 0.41, f"{arm.title()}   {values[-1]}", 12, col, True)
    step = 5 if g <= 40 else 10 if g <= 100 else 50 if g <= 500 else 100
    ax.set_xticks(sorted({1, g, *range(step, g - step // 3, step)}))
    text(
        f,
        0.033,
        0.048,
        "Generation    /    Both arms face the same draw each generation. The 4,900-game test stays separate.",
        11,
        "#9ae1bc",
    )
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "run", "art", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    with matplotlib.style.context("default"):
        draw(Box(args.root), args.run / "races.jsonl", args.art).savefig(args.out, dpi=128)

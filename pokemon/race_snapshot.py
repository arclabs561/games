"""Show the latest completed paired Tower race, using the archived tick log."""

import argparse
import json
from pathlib import Path

import matplotlib.style

from pokemon.frontier_style import CREAM, GOLD, GREEN, INK, MINT, ORANGE, VIOLET, Screen
from pokemon.overnight import ROUNDS, Box
from pokemon.teams_figures import TYPE_COLOR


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


def draw(box, source, art, *, checkpoint=None):
    history = paired(source)
    if not history:
        raise ValueError("No paired races yet")
    s, g = checkpoint or max(history)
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
    screen = Screen("BATTLE TOWER", f"LV 50   /   SEED {s:02}   /   GEN {g:04}", 920)
    screen.text(26, 91, f"EVOLUTION   /   {t[3].upper()} PLAYER", 13, MINT)
    screen.text(1170, 91, "SELECTION ONLY", 12, GOLD, "right")
    for i, n in enumerate(sets):
        x = 19 + 390 * i
        mon = sets[n]
        d = info[n]
        screen.panel(x, 116, 382, 489, "#dfd9fb", "#9884d9")
        screen.rect(x + 10, 126, 362, 42, "#504ea6")
        screen.text(x + 24, 148, n.upper(), 16, CREAM)
        screen.text(x + 354, 148, f"#{d['num']:03}", 12, "#dfdcff", "right")
        screen.rect(x + 10, 168, 362, 146, "#88e7c6")
        for y in range(169, 314, 5):
            screen.rect(x + 10, y, 362, 2, "#74dabb")
        for j, (a, b) in enumerate([(28, 191), (132, 268), (144, 181), (29, 281), (125, 211)]):
            c = (GOLD, "#ee5484", "#f7f7ff", "#6776ce", CREAM)[j]
            screen.rect(x + a - 3, b, 10, 4, c)
            screen.rect(x + a, b - 3, 4, 10, c)
        screen.sprite(art / f"{d['num']}.png", x + 16, 174, 134)
        screen.text(x + 161, 193, f"Lv.{mon['level']}  {mon['nature']}", 11)
        screen.text(x + 161, 224, mon["ability"], 11)
        screen.text(x + 161, 254, mon["item"] or "No item", 11)
        screen.text(x + 161, 288, "HP", 10)
        screen.rect(x + 189, 282, 96, 12, INK)
        screen.rect(x + 192, 285, 90, 6, "#23cb75")
        screen.text(x + 353, 288, d["stats"]["hp"], 11, INK, "right")
        screen.rect(x + 10, 315, 362, 139, "#e1f5f4")
        for j, m in enumerate(d["moves"]):
            y = 320 + j * 33
            kind = m["type"] or "?"
            screen.rect(x + 21, y, 108, 28, INK)
            screen.rect(x + 23, y + 2, 104, 23, TYPE_COLOR.get(kind.lower(), "#71879c"))
            screen.text(
                x + 75,
                y + 14,
                kind.upper(),
                10,
                "#101731"
                if kind.lower()
                in (
                    "electric",
                    "ice",
                    "ground",
                    "steel",
                    "grass",
                    "bug",
                    "normal",
                    "rock",
                    "flying",
                    "water",
                    "psychic",
                    "fire",
                )
                else "#ffffff",
                "center",
            )
            screen.text(x + 145, y + 14, m["name"], 12)
        screen.rect(x + 10, 455, 362, 31, "#514ea4")
        for j, k in enumerate(("hp", "atk", "def", "spa", "spd", "spe")):
            a = x + 90 + 50 * j
            screen.text(a, 471, k.upper(), 10, CREAM, "center")
            for row, data in enumerate((d["stats"], mon["ivs"], mon["evs"])):
                screen.text(a, 505 + 34 * row, data[k], 11, INK, "center", row == 0)
        for j, label in enumerate(("STAT", "IV", "EV")):
            screen.text(x + 21, 505 + 34 * j, label, 10, VIOLET)
    screen.panel(19, 620, 1162, 265)
    screen.pixel(42, 643, "SELECTION WINS", 3, INK)
    ax = screen.chart(90, 686, 1055, 144)
    for i, (arm, col) in enumerate(
        [("evolution", GREEN), ("control" if "control" in pair else "random", ORANGE)]
    ):
        values = [history[s, j][arm]["wins"] for j in range(1, g + 1)]
        ax.plot(
            range(1, g + 1),
            values,
            color=col,
            lw=1.2,
            alpha=0.45 if g > 30 else 1,
            marker="s" if g <= 30 else None,
            ms=4,
        )
        if g > 30:
            ax.plot(
                range(15, g + 1),
                [sum(values[j - 15 : j]) / 15 for j in range(15, g + 1)],
                color=col,
                lw=2.1,
            )
        screen.text(
            858 + i * 295, 655, f"{arm.upper()}  {values[-1]}/{sum(ROUNDS)}", 12, col, "right"
        )
    step = 5 if g <= 40 else 10 if g <= 100 else 50 if g <= 500 else 100
    ax.set_xticks(sorted({1, g, *range(step, g - step // 2, step)}))
    screen.text(
        600,
        901,
        "Generation   /   "
        + (
            "Bold lines show trailing 15-generation means."
            if g > 30
            else "Points show each generation."
        )
        + "   Same opponents in each pair.",
        10,
        CREAM,
        "center",
    )
    return screen.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "run", "art", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    with matplotlib.style.context("default"):
        draw(Box(args.root), args.run / "races.jsonl", args.art).savefig(args.out, dpi=128)

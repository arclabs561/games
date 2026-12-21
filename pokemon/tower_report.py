"""Check P5 from raw games and draw cross-play, model errors and team sheets."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.style
import numpy as np
from matplotlib.figure import Figure

from pokemon.dome_figures import (
    BLUE,
    GREEN,
    GRID,
    HERE,
    INK,
    MUTED,
    block,
    members,
    page,
    text,
)
from pokemon.tower import cross, interval, opponents, optimize, seed, tower_box


def recount(data, trace):
    cache = {}
    weather = Counter()
    panels = opponents()
    assert panels == data["panels"]
    with trace.open() as source:
        for line in source:
            r = json.loads(line)
            level, split, j, b = r["level"], r["split"], r["job"], r["battle"]
            key = (level, tuple(j["team"]), j["policy"], split)
            wins = cache.setdefault(key, [])
            i = len(wins)
            assert j["seed"] == seed(f"tower-P5-{level}-{split}-{i}")
            assert j["flip"] == i % 2 and j["foe"] == panels[split][i]
            assert b["pairs"] == [j["team"], j["foe"]]
            assert b["winner"] in ("", "p1", "p2")
            assert b["win"] == int(b["winner"] == ("p2" if i % 2 else "p1"))
            wins.append(b["win"])
            weather.update(b["weather"])
    assert dict(weather) == data["weather"]
    assert sum(map(len, cache.values())) == data["battles"]
    used = set()
    for level in (50, 60):
        section = data["levels"][str(level)]
        assert section["sets"] == tower_box(level)

        def score(team, player, split, level=level):
            key = level, tuple(team), player, split
            used.add(key)
            assert len(cache[key]) == len(panels[split])
            return cache[key]

        rows = []
        for s in range(1, 6):
            row = optimize(s, score)
            row["test"] = cross(row, score)
            rows.append(row)
        assert rows == section["searches"] and interval(rows) == section["interval"]
    assert used == set(cache)


def overview(data):
    f = page(
        "Battle Tower   /   Three against three",
        "Five search seeds per level. Each dot is one search on the same 56 fresh games. Bars show the mean.",
    )
    for i, (lv, d) in enumerate(data["levels"].items()):
        x = 0.05 + 0.49 * i
        text(
            f,
            x,
            0.80,
            "Lv. " + lv + ("   •   Open Level" if lv == "60" else "   •   Fixed level"),
            15,
            INK,
            True,
        )
        rows = d["searches"]
        for j, (key, label) in enumerate(
            [
                ("founder_base", "Starter trio + power"),
                ("founder_chosen", "Starter trio + selected player"),
                ("selected_base", "Selected trio + power"),
                ("selected_chosen", "Selected trio + selected player"),
            ]
        ):
            wins = [r["test"][key]["wins"] for r in rows]
            y = 0.728 - 0.117 * j
            color = GREEN if j == 3 else BLUE if j else MUTED
            text(f, x, y, label, 10, INK, j == 3)
            text(f, x + 0.402, y, f"{np.mean(wins):.1f} / 56", 11, color, True, "right")
            block(f, x, y - 0.057, 0.402, 0.029, GRID)
            block(f, x, y - 0.057, 0.402 * np.mean(wins) / 56, 0.029, color)
            for t, v in enumerate(wins):
                text(
                    f, x + 0.402 * v / 56, y - 0.043 + (t - 2) * 0.006, "●", 8, INK, True, "center"
                )
        lo, hi = d["interval"]
        text(
            f,
            x,
            0.274,
            f"Combined gain   /   95% interval  {lo * 100:+.1f} to {hi * 100:+.1f} pp",
            10,
            MUTED,
        )
        for k, label in enumerate(["Starter", "Selected"]):
            key = ("founder_base", "selected_chosen")[k]
            stats = [r["test"][key] for r in rows]
            text(f, x, 0.192 - 0.054 * k, label, 10, INK, True)
            text(
                f,
                x + 0.105,
                0.192 - 0.054 * k,
                f"{sum(s['clears'] for s in stats)}/40 perfect sets   •   longest run {max(s['longest'] for s in stats)}",
                10,
            )
    text(
        f,
        0.05,
        0.048,
        "A perfect set takes seven wins in a fixed block. A run may cross blocks. These are simulated opponents from a shared pool.",
        10,
        MUTED,
    )
    return f


def sheet(d, row, art):
    f = Figure(figsize=(13.5, 9), facecolor="#123c38")
    level = next(iter(d["sets"].values()))["level"]
    text(f, 0.033, 0.94, f"BATTLE TOWER    /    Lv. {level}", 20, "#faf7d5", True, mono=True)
    text(f, 0.966, 0.94, f"SEARCH  {row['seed']:02}", 14, "#9ae1bc", True, "right", True)
    for i, (label, key, team, player) in enumerate(
        [
            ("SELECTED", "selected_chosen", row["winner"]["team"], row["winner"]["player"]),
            ("STARTER", "founder_base", row["baseline"], "power"),
        ]
    ):
        v = row["test"][key]
        y = 0.47 - 0.439 * i
        text(
            f, 0.033, y + 0.405, label + "   /   " + player.upper(), 12, "#9ae1bc", True, mono=True
        )
        text(
            f,
            0.966,
            y + 0.405,
            f"{v['wins']}/56 wins   •   {v['clears']}/8 perfect sets   •   longest run {v['longest']}",
            12,
            "#faf7d5",
            True,
            "right",
        )
        members(f, d, team, art, y)
    return f


def inspection(scout, audit):
    f = page(
        "What the player and the model missed",
        "Dome pilot   /   Opening attacks from both sides and predictions for held-out species combinations",
    )
    text(f, 0.05, 0.79, "Opening moves with a stronger alternative", 14, INK, True)
    text(f, 0.95, 0.79, f"{audit['dominated']:,} / {audit['opening']:,}", 14, BLUE, True, "right")
    for i, (name, v) in enumerate(
        sorted(audit["examples"].items(), key=lambda p: -p[1]["count"])[:4]
    ):
        y = 0.715 - 0.066 * i
        text(f, 0.05, y, name, 10, INK, True)
        for j, k in enumerate(["selected", "better"]):
            a = v[k]
            text(
                f,
                0.355 + 0.265 * j,
                y,
                f"{a['name']}  {a['min']}–{a['max']} HP",
                11,
                BLUE if j == 0 else GREEN,
                True,
            )
        text(f, 0.95, y, str(v["count"]) + " picks", 10, INK, False, "right")
    text(
        f,
        0.05,
        0.443,
        "Blue shows the recorded choice. Green shows a higher noncritical damage range with at least equal priority and accuracy.",
        10,
        MUTED,
    )
    text(f, 0.05, 0.342, "Prediction error in wins out of 24", 14, INK, True)
    text(f, 0.95, 0.342, "Lower is better   /   5 folds", 10, MUTED, False, "right")
    for i, (k, title) in enumerate(
        [("mean", "Constant mean"), ("trees", "Extra Trees"), ("ridge", "Ridge regression")]
    ):
        y = 0.263 - 0.065 * i
        error = np.mean([e["mae"] for n, e in scout["errors"].items() if n.startswith(k)])
        text(f, 0.05, y, title, 11)
        block(f, 0.255, y - 0.015, 0.59, 0.03, GRID)
        block(f, 0.255, y - 0.015, 0.59 * error / 4, 0.03, GREEN if k == "ridge" else BLUE)
        text(f, 0.95, y, f"{error:.2f}", 11, INK, True, "right")
    text(
        f,
        0.05,
        0.05,
        "79 distinct ordered entries   /   73 groups   /   All orders of a trio share a fold. Extra Trees averages five seeds.",
        10,
        MUTED,
    )
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=HERE / "results/tower.json")
    p.add_argument("--trace", type=Path)
    p.add_argument("--portraits", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit", type=Path, default=HERE / "results/dome-audit.json")
    args = p.parse_args()
    data = json.loads(args.input.read_text())
    if args.trace:
        recount(data, args.trace)
    args.out.mkdir(exist_ok=True, parents=True)
    with matplotlib.style.context("default"):
        overview(data).savefig(args.out / "tower.png", dpi=150)
        inspection(
            json.loads((HERE / "results/dome-scout.json").read_text()),
            json.loads(args.audit.read_text()),
        ).savefig(args.out / "audit.png", dpi=150)
        if args.portraits:
            for lv, d in data["levels"].items():
                for r in d["searches"]:
                    sheet(d, r, args.portraits).savefig(
                        args.out / f"tower-{lv}-{r['seed']}.png", dpi=144
                    )

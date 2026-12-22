"""Recount P14 matched games and stopped streaks from saved simulator traces."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from pokemon.emerald_probe import LEADS, paired
from pokemon.frontier_style import CREAM, GREEN, INK, MINT, VIOLET, Screen
from pokemon.overnight import atomic, dump


def recount(run):
    def load(name):
        return json.loads((run / f"{name}.json").read_bytes())

    frozen = load("frozen")
    results = load("results")
    manifest = load("manifest")
    keys = {dump(team): name for name, team in frozen["teams"].items()}
    for name in LEADS:
        a, b = frozen["teams"][name], frozen["teams"][name + " revised"]
        if a[1:] != b[1:] or dict(a[0], moves=b[0]["moves"]) != b[0]:
            raise ValueError("Changes beyond lead moves")
    seen = {}
    games = defaultdict(list)
    n = caps = 0
    weather = Counter()
    turns = []
    with gzip.open(run / "battles.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            label = row["label"]
            team = row["team"]
            key = (
                (team[0]["species"], tuple(team[0]["moves"]))
                if label == "P14-screen"
                else keys[dump(team)]
            )
            values = games[label, key]
            if row["offset"] != len(values):
                raise ValueError("Missing or repeated games")
            for enc, result in zip(row["encounters"], row["results"], strict=True):
                pos = label, len(values)
                if seen.setdefault(pos, enc) != enc:
                    raise ValueError("Unpaired encounter")
                if label.startswith("P14-streak") and values and not values[-1]:
                    raise ValueError("Continued after a loss")
                n += 1
                caps += int(result["capped"])
                values.append(int(result["winner"] == "p1" and not result["capped"]))
                turns.append(result["turn"])
                for event in result.get("log", []):
                    if event.startswith("|-weather|") and "upkeep" not in event:
                        weather[event.split("|")[2]] += 1
    if n != results["games"] or caps != results["caps"]:
        raise ValueError("Game count mismatch")
    for phase, totals in results["panels"].items():
        for key, series in totals.items():
            for i, value in enumerate(series, 1):
                values = games[f"P14-{phase}-{i}", key]
                if sum(values) != value or len(values) != (
                    70 if phase == "late" else min(70, value + 1)
                ):
                    raise ValueError("Bad score or stopping point")
    comparisons = {}
    for name in LEADS:
        options = manifest["builds"][name]
        picked = results["selection"][name]
        for i, option in enumerate(options):
            v = games["P14-screen", (name, tuple(option["moves"]))]
            record = picked["records"][i]
            if record != dict(wins=sum(v), games=len(v), upper=sum(v) + 128 - len(v)):
                raise ValueError("Screen recount differs")
            best = picked["records"][picked["index"]]["wins"]
            if record["upper"] > best or (i < picked["index"] and record["upper"] == best):
                raise ValueError("Invalid screening bound")
        after = name + " revised"
        if results["contrasts"][name] != paired(
            results["panels"]["late"][name], results["panels"]["late"][after]
        ):
            raise ValueError("Paired interval mismatch")
        events = Counter()
        for i in range(1, 21):
            label = f"P14-late-{i}"
            for a, b in zip(games[label, name], games[label, after], strict=True):
                events[("neither", "gained", "lost", "both")[2 * a + b]] += 1
        comparisons[name] = events
    return dict(
        results=results,
        teams=frozen["teams"],
        paired_outcomes=comparisons,
        revision=manifest["revision"],
        compiled_engine=manifest["source"]["compiled"],
        trace_sha256=hashlib.sha256((run / "battles.jsonl.gz").read_bytes()).hexdigest(),
        longest_battle=max(turns),
        weather_in_detailed_logs=weather,
    )


def plot(data, art):
    results = data["results"]
    s = Screen("MOVE SWAPS", "P14   /   LV. 50   /   SAME TWO BACKUPS", 920)
    s.text(28, 96, "Do better moves help the same lead beat more late Tower opponents?", 16, MINT)
    s.text(
        28,
        130,
        "Each comparison uses the same 1,400 encounters. Only the four moves on the lead can change.",
        12,
        CREAM,
    )
    for x, name, num in [(18, "Salamence", 373), (608, "Metagross", 376)]:
        s.panel(x, 165, 574, 616)
        co = results["contrasts"][name]
        s.sprite(art / f"{num}.png", x + 25, 188, 96)
        s.pixel(x + 135, 203, name.upper(), 4, INK)
        s.text(x + 135, 252, f"{data['teams'][name][0]['nature']}   /   Lum Berry", 12)
        for j, (label, key, color) in enumerate(
            [("STOCK", name, VIOLET), ("REVISED", name + " revised", GREEN)]
        ):
            y = 315 + j * 117
            s.text(x + 30, y, label, 13, color)
            moves = data["teams"][key][0]["moves"]
            s.text(x + 30, y + 28, " / ".join(moves), 10, INK)
            n = co["stock" if not j else "alternative"]
            s.text(x + 544, y, f"{n:,} / 1,400   ({n / 1400:.1%})", 13, color, "right")
            s.rect(x + 31, y + 48, 510, 16, "#d6e2d8")
            s.rect(x + 31, y + 48, round(510 * n / 1400), 16, color)
            for t in range(5):
                s.rect(x + 31 + round(510 * t / 4), y + 47, 1, 18, INK)
                if j:
                    s.text(x + 31 + round(510 * t / 4), y + 82, f"{25 * t}%", 9, INK, "center")
        s.text(x + 30, 566, "Change in win rate", 12)
        s.text(
            x + 544,
            566,
            f"{100 * co['difference']:+.2f} points",
            14,
            GREEN if co["difference"] > 0 else VIOLET,
            "right",
        )
        lo, hi = co["interval"]
        s.text(x + 30, 599, f"95% paired interval   {lo * 100:+.2f} to {hi * 100:+.2f} points", 11)
        counts = data["paired_outcomes"][name]
        s.text(
            x + 30,
            631,
            f"{counts['gained']} losses became wins. {counts['lost']} wins became losses.",
            11,
        )
        s.rect(x + 29, 660, 513, 2, "#aecdbf")
        s.text(x + 30, 689, "SEPARATE STREAK TEST   /   20 starts", 11)
        for j, k in enumerate([name, name + " revised"]):
            r = results["symbols"][k]
            s.text(
                x + 30,
                721 + 26 * j,
                f"{'Stock  ' if not j else 'Revised'}   median {r['median']:4g} wins   Silver {r['silver']:2}/20   Gold {r['gold']:2}/20",
                10,
            )
    s.text(
        30,
        812,
        "Bars show wins per 100 late battles. Intervals resample 20 paired panels of 70 battles.",
        11,
        MINT,
    )
    s.text(
        30,
        846,
        "Streaks start at battle one and end on the first loss or after 70 wins. Silver needs 35 wins.",
        11,
        CREAM,
    )
    s.text(
        30,
        880,
        "Fixed Swampert and Manectric backups. Approximate trainers and player. No cartridge guarantee.",
        11,
        CREAM,
    )
    return s.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    atomic(args.out, recount(args.run))

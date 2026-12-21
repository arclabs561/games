"""Describe evaluated P11 entrants across completed paired generations."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from itertools import combinations
from math import comb, perm
from pathlib import Path

import matplotlib.style
from matplotlib.ticker import PercentFormatter

from pokemon.frontier_style import CREAM, GREEN, INK, ORANGE, PAPER, VIOLET, Screen

ARMS = ("Combined", "Evolution", "Control")
COLORS = (VIOLET, GREEN, ORANGE)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(payload, ids, step):
    """Encode one byte per species, preserving order and repeated entrant slots."""
    seed, generation = divmod(step - 1, 1000)
    row = bytearray()
    for i, arm in enumerate(ARMS[1:]):
        race = payload["races"][i]
        batch = payload["batches"][4 * i]
        if (race["seed"], race["generation"], race["arm"]) != (
            seed + 1,
            generation + 1,
            arm.lower(),
        ):
            raise ValueError("Unexpected race order")
        if (
            batch["teams"] != race["entrants"]
            or len(batch["teams"]) != 64
            or len(batch["results"]) != 64
            or any(len(v) != 15 for v in batch["results"])
        ):
            raise ValueError("Incomplete first round")
        for team in race["entrants"]:
            trio = bytes(ids[g[0]] for g in team[:3])
            if len(set(trio)) != 3:
                raise ValueError("Invalid trio")
            row.extend(trio)
    return bytes(row)


def entrants(run, out, *, encode=extract, stride=384, namespace=""):
    raw = (run / "manifest.json").read_bytes()
    config = json.loads(raw)["config"]
    box = (Path(__file__).parent / "results/width.json").read_bytes()
    if config["prefix"] != "P11" or config["source"]["results/width.json"] != digest(box):
        raise ValueError("Unexpected run or species pool")
    names = sorted(json.loads(box)["sets"])
    ids = {name: i for i, name in enumerate(names)}
    root = run / "checkpoints"
    pointer = json.loads((root / "latest.json").read_bytes())
    limit = min(pointer["step"], 20000)
    if limit < 1:
        raise ValueError("No completed generation")
    latest_receipt = (root / f"{pointer['step']:012}" / "receipt.json").read_bytes()
    if digest(latest_receipt) != pointer["receipt_sha256"]:
        raise ValueError("Checkpoint pointer mismatch")
    cache = out / (namespace + digest(raw) + ".bin")
    data = bytearray()
    if cache.exists():
        stored = cache.read_bytes()
        if stored[:64] != digest(stored[64:]).encode() or len(stored[64:]) % stride:
            raise ValueError("Damaged coverage cache")
        data.extend(stored[64:])
    if len(data) > stride * limit:
        raise ValueError("Checkpoint regression")
    for step in range(len(data) // stride + 1, limit + 1):
        folder = root / f"{step:012}"
        receipt = (folder / "receipt.json").read_bytes()
        record = json.loads(receipt)
        packed = (folder / "payload.json.gz").read_bytes()
        if record["step"] != step or digest(packed) != record["payload"]:
            raise ValueError("Payload mismatch")
        row = encode(json.loads(gzip.decompress(packed)), ids, step)
        if len(row) != stride:
            raise ValueError("Invalid encoded checkpoint size")
        data.extend(row)
    temp = cache.with_suffix(".part")
    temp.write_bytes(digest(data).encode() + data)
    temp.replace(cache)
    return names, bytes(data)


def measure(data, n):
    if not data or len(data) % 384:
        raise ValueError("Expected complete paired generations")
    denominators = (perm(n, 3), comb(n, 3), comb(n, 2), n, n)
    histories = []
    counts = []
    for start, end in ((0, 384), (0, 192), (192, 384)):
        ordered, teams, pairs = set(), set(), set()
        seen, leads = Counter(), Counter()
        rows = []
        for j in range(0, len(data), 384):
            for i in range(j + start, j + end, 3):
                trio = data[i : i + 3]
                seen.update(trio)
                leads[trio[0]] += 1
                if trio not in ordered:
                    ordered.add(trio)
                    key = bytes(sorted(trio))
                    if key not in teams:
                        teams.add(key)
                        pairs.update(combinations(key, 2))
            rows.append((len(ordered), len(teams), len(pairs), len(seen), len(leads)))
        counts.append((seen, leads, len(data) // 384 * ((end - start) // 3)))
        histories.append(rows)
    return denominators, histories, counts


def draw(names, denoms, histories, counts):
    steps = len(histories[0])
    screen = Screen("TEAM COVERAGE", f"STUDY 11   /   {steps:,} PAIRED GENERATIONS", 1020)
    screen.text(24, 94, f"{counts[0][2]:,} BATTLE ENTRIES   /   LV 50", 12, CREAM)
    for i, arm in enumerate(ARMS):
        x = 644 + 178 * i
        screen.rect(x, 79, 158, 31, PAPER)
        screen.rect(x, 79, 8, 31, COLORS[i])
        screen.text(x + 84, 95, arm.upper(), 11, COLORS[i], "center")
    for k, title in enumerate(
        (
            "ORDERED TRIOS",
            "UNORDERED TRIOS",
            "TEAMMATE PAIRS",
            "SPECIES",
            "NEW TRIOS",
            "TEAM FREQUENCY",
        )
    ):
        x = 18 + 588 * (k % 2)
        y = 123 + 289 * (k // 2)
        screen.panel(x, y, 576, 282, PAPER, "#948bd5")
        screen.pixel(x + 22, y + 22, title, 3, INK)
        if k < 4:
            num = histories[0][-1][k]
            screen.text(
                x + 551,
                y + 34,
                f"{num / denoms[k]:.4%}" if k < 2 else f"{num / denoms[k]:.2%}",
                14,
                VIOLET,
                "right",
            )
            screen.text(
                x + 22,
                y + 64,
                f"{num:,} of {denoms[k]:,}"
                + ("    /    log scale for generations" if k == 3 else ""),
                10,
            )
        else:
            screen.text(
                x + 22,
                y + 64,
                "Per 100 entries over the last 25 generations"
                if k == 4
                else "Share of entries containing each Pokémon",
                10,
            )
        ax = screen.chart(x + 93, y + 87, 452, 147)
        if k < 5:
            for rows, color in zip(histories, COLORS, strict=True):
                if k < 4:
                    ax.plot(
                        range(1, steps + 1), [r[k] / denoms[k] for r in rows], color=color, lw=2
                    )
                else:
                    total = 128 if rows is histories[0] else 64
                    values = [
                        100 * (r[0] - (rows[i - 25][0] if i >= 25 else 0)) / (25 * total)
                        for i, r in enumerate(rows)
                        if i >= 24
                    ]
                    ax.plot(range(25, steps + 1), values, color=color, lw=1.7)
            ax.set_ylim(bottom=0)
            if k < 4:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if k == 3:
                ax.set_xscale("log")
            ax.set_xlim(1, max(steps, 2))
        else:
            top = [i for i, _ in counts[0][0].most_common(7)][::-1]
            for j, (seen, _, total) in enumerate(counts[1:]):
                ax.barh(
                    [i + 0.18 - 0.36 * j for i in range(len(top))],
                    [seen[i] / total for i in top],
                    height=0.3,
                    color=COLORS[j + 1],
                )
            ax.set_yticks(range(len(top)), [names[i] for i in top])
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(False)
    screen.text(
        600,
        1000,
        "Line charts follow completed generations. Coverage counts species lineups, including repeat entries only in frequency.",
        10,
        CREAM,
        "center",
    )
    return screen.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    names, data = entrants(args.run, out)
    if args.steps is not None:
        if not 0 < args.steps <= len(data) // 384:
            parser.error("Incomplete prefix")
        data = data[: args.steps * 384]
    denoms, histories, counts = measure(data, len(names))
    with (out / "species.part").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["species", "arm", "appearances", "entrant_slots", "inclusion_pct", "lead_pct"]
        )
        for i, name in enumerate(names):
            for arm, (seen, leads, total) in zip(ARMS, counts, strict=True):
                writer.writerow(
                    [name, arm, seen[i], total, 100 * seen[i] / total, 100 * leads[i] / total]
                )
    (out / "species.part").replace(out / "species.csv")
    with (out / "history.part").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "step",
                "arm",
                "ordered",
                "unordered",
                "pairs",
                "species",
                "leads",
                "new_ordered",
                "new_species",
            ]
        )
        for arm, rows in zip(ARMS, histories, strict=True):
            for i, r in enumerate(rows):
                writer.writerow(
                    [
                        i + 1,
                        arm,
                        *r,
                        r[0] - (rows[i - 1][0] if i else 0),
                        r[3] - (rows[i - 1][3] if i else 0),
                    ]
                )
    (out / "history.part").replace(out / "history.csv")
    with matplotlib.style.context("default"):
        draw(names, denoms, histories, counts).savefig(out / "coverage.part", format="png", dpi=120)
    (out / "coverage.part").replace(out / "coverage.png")
    print(len(histories[0]), denoms, [rows[-1] for rows in histories])
    print(
        "First full species coverage",
        next((i + 1 for i, r in enumerate(histories[0]) if r[3] == len(names)), None),
    )


if __name__ == "__main__":
    main()

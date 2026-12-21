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
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

ARMS = ("Combined", "Evolution", "Control")
COLORS = ("#fff5ca", "#67e5ba", "#ffa76b")
INK = "#d0e7de"
BG = "#102b2b"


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


def entrants(run, out):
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
    cache = out / (digest(raw) + ".bin")
    data = bytearray()
    if cache.exists():
        stored = cache.read_bytes()
        if stored[:64] != digest(stored[64:]).encode() or len(stored[64:]) % 384:
            raise ValueError("Damaged coverage cache")
        data.extend(stored[64:])
    if len(data) > 384 * limit:
        raise ValueError("Checkpoint regression")
    for step in range(len(data) // 384 + 1, limit + 1):
        folder = root / f"{step:012}"
        receipt = (folder / "receipt.json").read_bytes()
        record = json.loads(receipt)
        packed = (folder / "payload.json.gz").read_bytes()
        if record["step"] != step or digest(packed) != record["payload"]:
            raise ValueError("Payload mismatch")
        data.extend(extract(json.loads(gzip.decompress(packed)), ids, step))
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
    fig = Figure(figsize=(14, 10), facecolor=BG)

    def label(x, y, s, size=11, color=INK):
        fig.text(x, y, s, color=color, size=size, weight="bold" if size >= 13 else "normal")

    label(0.045, 0.946, "Battle-evaluated coverage of Tower species lineups", 21, COLORS[0])
    label(
        0.045,
        0.907,
        f"P11   /   Lv. 50 singles     •     {steps:,} paired generations     •     Seed {(steps - 1) // 1000 + 1} of 20     •     {counts[0][2]:,} entrant slots",
    )
    for i, arm in enumerate(ARMS):
        label(0.59 + 0.133 * i, 0.86, arm, 13, COLORS[i])
    label(0.045, 0.86, "Distinct lineups seen so far", 13)

    def axes(x, y, w, h):
        ax = fig.add_axes((x, y, w, h), facecolor=BG)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=INK, length=0, pad=6, labelsize=9)
        ax.grid(axis="y", color="#325352")
        ax.set_axisbelow(True)
        return ax

    for k, title in enumerate(("Ordered trios", "Unordered trios", "Teammate pairs", "Species")):
        x = 0.088 + (k % 2) * 0.485
        y = 0.595 - (k // 2) * 0.26
        ax = axes(x, y, 0.382, 0.143)
        label(x, y + 0.191, title, 14, COLORS[0])
        num = histories[0][-1][k]
        label(
            x,
            y + 0.161,
            f"{num:,} / {denoms[k]:,}    •    {num / denoms[k]:.4%}"
            if k < 2
            else f"{num:,} / {denoms[k]:,}    •    {num / denoms[k]:.2%}",
        )
        for rows, color in zip(histories, COLORS, strict=True):
            ax.plot(range(1, steps + 1), [r[k] / denoms[k] for r in rows], color=color, lw=1.9)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if k == 3:
            ax.set_xscale("log")
            label(x + 0.192, y + 0.191, "Generation on log scale", 10)
        ax.set_xlim(1, max(steps, 2))
    ax = axes(0.088, 0.075, 0.382, 0.158)
    label(0.088, 0.28, "New permutations per 100 entries", 13, COLORS[0])
    label(0.088, 0.252, "Trailing 25 generations  •  includes returning parents", 10)
    for rows, color, (_, _, total) in zip(histories, COLORS, counts, strict=True):
        values = [
            100 * (r[0] - (rows[i - 25][0] if i >= 25 else 0)) / (min(i + 1, 25) * (total // steps))
            for i, r in enumerate(rows)
        ]
        ax.plot(range(25, steps + 1), values[24:], color=color, lw=1.7)
    ax.set_ylim(bottom=0)
    ax.set_xlim(1, max(steps, 2))
    label(0.088, 0.021, "Line charts count completed paired generations.", 10)
    ax = axes(0.618, 0.046, 0.335, 0.184)
    label(0.573, 0.28, "Most frequently entered Pokémon", 13, COLORS[0])
    label(0.573, 0.252, "Share of teams containing each species  •  all generations", 10)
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
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    names, data = entrants(args.run, out)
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

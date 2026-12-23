"""Recount P49 frozen populations and retain all held-out outcomes for reanalysis."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pokemon.overnight import HERE, atomic
from pokemon.p46 import legal
from pokemon.p49 import POINTS, SEEDS, breed, initial, lineup, rng
from pokemon.p49_stats import summarize
from pokemon.scale_audit import verify


def read(path):
    return json.loads(path.read_bytes())


def recount(frozen):
    row = frozen["record"]
    gen, i = row["generation"], row["seed"]
    a, b = frozen["pools"]
    fixed, moving = frozen["history"]
    verify(len(fixed) == len(moving) == 5 and fixed[0] == moving[0], "Founders")
    parents = [initial(pool, rng(gen, i, f"pool-{j}")) for j, pool in enumerate((a, b))]
    verify(row["founder"] == lineup(a, parents[0][0]), "Reference team")
    counts = Counter()
    for active, history in enumerate([fixed, moving]):
        left, right = parents
        mutations = rng(gen, i, "challengers")
        replies = rng(gen, i, "opposition")
        for epoch, r in enumerate(history):
            verify(left == r["teams"] and right == r["rivals"], "Unreproducible generation")
            for pop, pool in [(left, a), (right, b)]:
                verify(
                    len(set(map(tuple, pop))) == 6 and all(legal(t, pool) for t in pop),
                    "Illegal or duplicate roster",
                )
            verify(len(r["results"]) == 36, "Incomplete crossplay")
            x, y = [0] * 6, [0] * 6
            for k, pair in enumerate(r["results"]):
                verify(len(pair) == 2, "Side swap")
                counts.update(pair)
                for outcome in pair:
                    x[k // 6] += POINTS[outcome]
                    y[k % 6] += 2 - POINTS[outcome]
            for pop, scores, order in [(left, x, r["left"]), (right, y, r["right"])]:
                verify(
                    sorted(order) == list(range(6))
                    and [(-scores[z], pop[z]) for z in order]
                    == sorted(zip([-n for n in scores], pop, strict=True)),
                    "Selection",
                )
            if epoch < 4:
                left = breed(left, r["left"], a, mutations)
                if active:
                    right = breed(right, r["right"], b, replies, True)
        verify(
            row["team" if active else "static"] == lineup(a, left[history[-1]["left"][0]]), "Winner"
        )
    verify(row["opponent"] == lineup(b, right[moving[-1]["right"][0]]), "Rival")
    return counts


def report(folder):
    raw = read(folder / "raw.json")
    final = read(folder / "status.json")
    verify(final["phase"] == "complete", "Incomplete run")
    reference = read(HERE / "results/p46.json")
    champions = [
        [
            r["teams"]["evolved"]
            for r in sorted(reference["rows"], key=lambda r: r["seed"])
            if r["generation"] == gen
        ]
        for gen in range(1, 5)
    ]
    verify(champions == raw["champions"], "Panel drift")
    counts = Counter()
    for row in raw["rows"]:
        g, i = row["generation"], row["seed"]
        frozen = read(folder / f"train-{g}-{i}.json")
        verify(
            frozen["record"] == {k: v for k, v in row.items() if k != "results"},
            "Frozen team drift",
        )
        verify(row == read(folder / f"test-{g}-{i}.json"), "Test drift")
        counts.update(recount(frozen))
        for j, arm in enumerate(("founder", "static")):
            if row[arm] == row["team"]:
                verify(row["results"][j] == row["results"][2], "Identity control")
    verify(sum(counts.values()) == 184320, "Training budget")
    generations = summarize(raw["rows"], champions)
    for g in generations:
        for example, r in zip(
            g["examples"],
            [r for r in raw["rows"] if r["generation"] == g["generation"]],
            strict=True,
        ):
            example["results"] = r["results"]
    return dict(
        games=215040,
        training=dict(counts),
        tests=30720,
        seeds=SEEDS,
        generations=generations,
        **{k: v for k, v in raw.items() if k not in ("champions", "rows")},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    atomic(args.out, report(args.folder))

"""Compare the copying rules in P93, paired by seed and shared test lists."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.p90 import centered, design, ridge
from pokemon.p93 import RULES, SEEDS
from pokemon.tower_pvalues import HERE, flips, holm

DRAWS = 10_000
SECONDARY = (
    ("prestige", "success"),
    ("conformist", "success"),
    ("lamarck", "success"),
    ("lamarck", "baldwin"),
)


def member_ranks(source):
    """Rank species by their P75 member score, 1 for the best."""
    species = sorted(source["presets"])
    index = {s: i for i, s in enumerate(species)}
    scores = np.array([s["score"] for s in source["screen"]], float)
    groups = np.arange(len(scores)) // 4000
    x = design([s["names"] for s in source["screen"]], index)
    w = ridge(x, centered(scores, groups))[: len(species)]
    rank = np.empty(len(species), int)
    rank[np.argsort(-w)] = np.arange(1, len(species) + 1)
    return rank


def gap(new, old):
    """Mean gap of seed-by-list tables, resampling seeds and lists."""
    d = new - old
    rng = np.random.default_rng(93)
    draws = [
        d[
            np.ix_(rng.integers(0, d.shape[0], d.shape[0]), rng.integers(0, d.shape[1], d.shape[1]))
        ].mean()
        for _ in range(DRAWS)
    ]
    seeds = d.mean(1)
    return dict(
        mean=round(float(d.mean()), 2),
        interval=[round(float(q), 2) for q in np.quantile(draws, [0.025, 0.975])],
        p=flips(seeds),
        seeds_ahead=int((seeds > 0).sum()),
    )


def report(raw, ranks):
    by = {(r["rule"], r["seed"]): r for r in raw["rows"]}
    if len(by) != len(raw["rows"]) or len(by) != len(RULES) * SEEDS:
        raise ValueError("Missing or repeated run")
    tables = {k: np.array([np.mean(by[k, s]["test"], axis=0) for s in range(SEEDS)]) for k in RULES}
    rows = {}
    for k in RULES:
        runs = [by[k, s] for s in range(SEEDS)]
        named = [t for r in runs for t in r["named"]]
        curve = np.mean([np.reshape(r["scores"], (15, -1)).mean(1) for r in runs], axis=0)
        rows[k] = dict(
            mean=round(float(tables[k].mean()), 2),
            seeds=[round(float(x), 2) for x in tables[k].mean(1)],
            silver=round(float(np.mean([np.array(r["test"]) >= 35 for r in runs])), 3),
            passengers=round(float(np.mean([ranks[t].max() > len(ranks) / 2 for t in named])), 3),
            search=round(float(np.mean([r["scores"] for r in runs])), 2),
            first=round(float(curve[0]), 1),
            last=round(float(curve[-1]), 1),
            distinct=round(
                float(np.mean([len({tuple(sorted(t)) for t in r["trios"]}) for r in runs]))
            ),
            members=[
                [raw["species"][i], n]
                for i, n in Counter(i for t in named for i in t).most_common(6)
            ],
        )
    secondary = {f"{a} minus {b}": gap(tables[a], tables[b]) for a, b in SECONDARY}
    for r, h in zip(secondary.values(), holm([r["p"] for r in secondary.values()]), strict=True):
        r["holm"] = h
    return dict(
        revision=raw["revision"],
        seconds=raw["seconds"],
        rules=rows,
        primary=gap(tables["content"], tables["success"]),
        secondary=secondary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ranks = member_ranks(json.loads((HERE / "p75.json").read_bytes()))
    args.out.write_text(
        json.dumps(report(json.loads(args.raw.read_bytes()), ranks), indent=2) + "\n"
    )

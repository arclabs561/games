"""Cross two Gen III greedy players on identical frozen trios."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.overnight import atomic
from pokemon.p55 import execute, games, panel
from pokemon.p55_analysis import panel as points
from pokemon.scale_audit import verify

POLICIES = ("GG", "VG", "GV", "VV")


def evaluate(proc, row):
    i = row["i"]
    opponents = panel(proc, i, 1, 32, study=56)
    return dict(
        i=i,
        outcomes={
            key: games(proc, row["teams"], opponents, 2, f"P56-test-{i}", policy=key)
            for key in POLICIES
        },
    )


def summarize(rows):
    verify([row["i"] for row in rows] == list(range(64)), "Missing runs")
    values = []
    counts = Counter()
    for row in rows:
        results = row["outcomes"]
        verify(set(results) == set(POLICIES), "Missing player pairing")
        values.append([points(results[key], 32, 4).mean() for key in POLICIES])
        counts.update(x for arms in results.values() for arm in arms for s in arm for x in s)
    scores = np.array(values)
    gains = scores[:, 1::2] - scores[:, ::2]
    delta = gains.mean(axis=1)
    draws = np.random.default_rng(56).integers(64, size=(10000, 64))
    interval = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist()
    flips = np.random.default_rng(560).choice([-1, 1], size=(49999, 64))
    p = (1 + int((np.abs(flips @ delta) >= abs(delta.sum())).sum())) / 50000
    return dict(
        means=dict(zip(POLICIES, scores.mean(axis=0).tolist(), strict=True)),
        by_opponent=gains.mean(axis=0).tolist(),
        difference=float(delta.mean()),
        iqm=float(np.sort(delta)[16:48].mean()),
        interval=interval,
        p=p,
        advance=bool(interval[0] > 0 and p < 0.05 and (gains.mean(axis=0) >= 0).all()),
        counts=dict(counts),
        better=int((delta > 0).sum()),
        worse=int((delta < 0).sum()),
        tied=int((delta == 0).sum()),
    )


def run(deps, out):
    result = execute(
        deps,
        out,
        "p49.js",
        [("test", evaluate)],
        [
            "p56.py",
            "p55.py",
            "p55_analysis.py",
            "p53.py",
            "p49.js",
            "p46.js",
            "generation_policy.js",
            "generation_policy_v2.js",
        ],
    )
    result["summary"] = summarize(result["rows"])
    atomic(out / "p56.json", result)
    atomic(out / "status.json", dict(phase="complete"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

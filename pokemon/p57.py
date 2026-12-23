"""Compare mean and bottom-quarter selection at every generation."""

import argparse
from collections import Counter
from pathlib import Path

from pokemon.overnight import atomic
from pokemon.p49 import POINTS, initial, lineup
from pokemon.p53 import generate, proposals, stream
from pokemon.p53_report import read
from pokemon.p55 import execute, games, panel
from pokemon.p55_analysis import compare, tail_scores
from pokemon.p55_analysis import panel as points
from pokemon.scale_audit import verify


def rank(teams, matrix, protect):
    return sorted(
        range(len(teams)),
        key=lambda j: (-sum(sorted(matrix[j])[:3]) if protect else 0, -sum(matrix[j]), teams[j]),
    )


def train(proc, row):
    i = row["i"]
    pool = generate(proc, i, 1, 57)
    founders = initial(pool, stream("initial", i, study=57))
    histories = [[], []]
    for epoch in range(8):
        rivals = panel(proc, i, epoch + 2, 12, study=57)
        for arm, h in enumerate(histories):
            teams = proposals(h, pool, i, epoch - 1, "uniform", 57)[0] if epoch else founders
            outcomes = games(
                proc,
                [lineup(pool, t) for t in teams],
                rivals,
                2,
                f"P57-practice-{i}-{epoch}",
                policy="VV",
            )
            matrix = [[sum(POINTS[x] for x in s) for s in a] for a in outcomes]
            h.append(
                dict(teams=teams, matrix=matrix, order=rank(teams, matrix, arm), outcomes=outcomes)
            )
    verify(histories[0][0]["outcomes"] == histories[1][0]["outcomes"], "Founder drift")
    teams = [lineup(pool, h[-1]["teams"][h[-1]["order"][0]]) for h in histories]
    return dict(i=i, teams=teams, histories=histories)


def summarize(rows):
    verify([r["i"] for r in rows] == list(range(64)), "Missing runs")
    rules = []
    counts = Counter()
    changed = 0
    for row in rows:
        same = row["teams"][0] == row["teams"][1]
        changed += not same
        verify(not same or row["test"][0] == row["test"][1], "Paired score drift")
        rules.append(tail_scores(points(row["test"], 32, 8, 2), [0, 1]))
        counts.update(row["practice"])
        counts.update(x for arm in row["test"] for s in arm for x in s)
    verify(sum(counts.values()) == 327680 and counts.keys() <= POINTS.keys(), "Budget")
    return dict(changed=changed, counts=dict(counts), **compare(rules, 57))


def run(deps, out):
    def test(proc, row):
        i = row["i"]
        frozen = read(out / f"train-{i}.json")
        verify(frozen["i"] == i, "Index")
        teams = frozen["teams"]
        counts = Counter(
            x for h in frozen["histories"] for r in h for a in r["outcomes"] for s in a for x in s
        )
        result = games(
            proc, teams, panel(proc, i, 10, 32, study=57), 4, f"P57-test-{i}", policy="VV"
        )
        return dict(i=i, teams=teams, practice=dict(counts), test=result)

    result = execute(
        deps,
        out,
        "p49.js",
        [("train", train), ("test", test)],
        [
            "p57.py",
            "p55.py",
            "p55_analysis.py",
            "p53.py",
            "p49.py",
            "p49.js",
            "p46.js",
            "generation_policy_v2.js",
        ],
        frozen=False,
    )
    result["summary"] = summarize(result["rows"])
    atomic(out / "p57.json", result)
    atomic(out / "status.json", dict(phase="complete"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

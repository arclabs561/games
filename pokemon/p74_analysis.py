"""Recount each population and compare the same finalists under both players."""

import argparse
from pathlib import Path

import numpy as np

from pokemon.overnight import atomic
from pokemon.p53_report import read
from pokemon.p69_analysis import identity, lengths, verify_team
from pokemon.p74 import ARMS, SEEDS
from pokemon.p74_counts import summarize
from pokemon.scale_audit import verify


def contrast(values):
    v = np.asarray(values, dtype=float)
    verify(v.shape == (SEEDS,) and np.isfinite(v).all(), "Seed differences")
    draws = np.random.default_rng(74).choice(v, (10000, SEEDS)).mean(axis=1)
    null = np.random.default_rng(74).choice([-1, 1], (100000, SEEDS)) @ v
    p = float((1 + sum(abs(null) >= abs(v.sum()) - 1e-10)) / 100001)
    lo, hi = np.quantile(draws, [0.025, 0.975]).tolist()
    return dict(
        mean=float(v.mean()),
        interval=[lo, hi],
        middle=float(np.sort(v)[8:24].mean()),
        p=p,
        advance=bool(v.mean() > 0.5 and lo > 0 and p < 0.05),
    )


def audit_row(row):
    builds = row["candidates"]
    verify(len(builds) == len({identity(b["team"]) for b in builds}) == 36, "Build budget")

    def names(b):
        return [m["species"] for m in b["team"]]

    for b in builds:
        verify_team(b["team"], b["stats"])
        verify(not b["program"] or row["arm"] == "joint" and len(b["program"]) <= 3, "Player leak")
        if row["arm"] == "build":
            verify(names(b) == names(builds[0]), "Fixed lineup changed")
    rounds = row["rounds"]
    verify(len(rounds) == 5, "Missing population")
    for g, panel in enumerate([*rounds, row["selection"]]):
        if g == 5:
            ids = sorted({0, *(p["winner"] for p in rounds)})
        elif not g:
            ids = list(range(8))
        else:
            previous = rounds[g - 1]
            ids = [previous["winner"], *range(7 * g + 1, 7 * g + 8)]
            for j in ids[1:]:
                b = builds[j]
                verify(len(b["draws"]) == len(b["parents"]) == 2, "Missing parents")
                for t, draw in enumerate(b["draws"]):
                    verify(
                        len(set(draw)) == len(draw) == 3
                        and set(draw) <= set(previous["ids"])
                        and (not t or b["parents"][0] not in draw),
                        "Parent pool",
                    )
                    verify(
                        min(draw, key=lambda x: (-sum(previous["scores"][str(x)]), x))
                        == b["parents"][t],
                        "Wrong parent",
                    )
        scores = panel["scores"]
        verify(ids == panel["ids"] and set(scores) == set(map(str, ids)), "Population mismatch")
        for v in scores.values():
            lengths(v, 4 if g == 5 else 3)
        verify(min(ids, key=lambda i: (-sum(scores[str(i)]), i)) == panel["winner"], "Wrong winner")


def analyze(raw):
    rows, tests = raw["rows"], raw["tests"]
    verify(
        len(rows) == len(tests) == SEEDS and len({g[0]["original"] for g in rows}) == SEEDS,
        "Seed count",
    )
    for i, (group, test) in enumerate(zip(rows, tests, strict=True)):
        verify([r["arm"] for r in group] == list(ARMS), "Arm order")
        for r in group:
            verify(
                r["seed"] == i
                and r["candidates"][:8] == group[0]["candidates"][:8]
                and r["rounds"][0] == group[0]["rounds"][0],
                "Unpaired founders",
            )
            audit_row(r)
        verify(set(test) == {"original", *ARMS, "joint_fixed", "roster_joint"}, "Test groups")
        for scores in test.values():
            lengths(scores, 12)
        joint = group[-1]
        if not joint["candidates"][joint["selection"]["winner"]]["program"]:
            verify(
                test["joint_fixed"] == test["joint"] and test["roster_joint"] == test["roster"],
                "Player mismatch",
            )
    allrows = [r for group in rows for r in group]
    scores = {k: np.array([r[k] for r in tests]).mean(axis=1) for k in tests[0]}
    return dict(
        means={k: float(v.mean()) for k, v in scores.items()},
        primary=contrast(scores["joint"] - scores["roster"]),
        diversity=summarize(allrows),
        pooled=summarize([dict(r, arm="all") for r in allrows])["all"],
        rules_selected=sum(
            bool(g[-1]["candidates"][g[-1]["selection"]["winner"]]["program"]) for g in rows
        ),
    )


def report(folder):
    raw = read(folder / "raw.json")
    verify(raw["rows"] == read(folder / "select.json"), "Selection changed")
    verify(read(folder / "status.json")["stage"] == "complete", "Incomplete trial")
    for k, v in raw["totals"].items():
        verify(sum(c[k] for c in raw["counts"].values()) == v, "Accounting")
    return dict(**raw, summary=analyze(raw))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    atomic(args.out, report(args.folder))

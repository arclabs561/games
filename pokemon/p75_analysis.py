"""Audit staged trio selection and paired variation in the final builds."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p53_report import read
from pokemon.p69_analysis import identity, lengths, verify_team
from pokemon.p71_analysis import edited
from pokemon.scale_audit import verify


def shortlist(screen):
    verify(len(screen) == 20000, "Screen size")
    names = [tuple(sorted(r["names"])) for r in screen]
    verify(len(set(names)) == 20000 and all(len(set(n)) == 3 for n in names), "Distinct trios")
    for r in screen:
        lengths([r["score"]], 1)
    promoted = [
        j
        for start in range(0, 20000, 4000)
        for j in sorted(range(start, start + 4000), key=lambda j: (-screen[j]["score"], j))[:120]
    ]
    verify({j for j, r in enumerate(screen) if "retest" in r} == set(promoted), "Promoted entrants")
    for j in promoted:
        lengths(screen[j]["retest"], 5)
    return sorted(promoted, key=lambda j: (-sum(screen[j]["retest"]), j))[:24]


def validate_finalist(row):
    builds = row["builds"]
    verify(len(builds) == len({identity(b["team"]) for b in builds}) == 13, "Distinct builds")
    verify(builds[0]["op"] == "original", "Missing original")
    verify(
        Counter(b["op"] for b in builds[1:])
        == Counter(dict(move=3, item=3, training=3, specimen=3)),
        "Edit balance",
    )
    original = builds[0]["team"]
    names = [m["species"] for m in original]
    for i, b in enumerate(builds):
        verify_team(b["team"], b["stats"])
        verify([m["species"] for m in b["team"]] == names, "Changed lineup")
        lengths(b["select"], 8)
        lengths(b["test"], 24)
        if i:
            edited(b, original)
        for m in b["team"]:
            expected = 0 if "Frustration" in m["moves"] and "Return" not in m["moves"] else 255
            verify(m["happiness"] == expected, "Friendship")
    verify(
        row["winner"] == min(range(13), key=lambda j: (-sum(builds[j]["select"]), j)),
        "Frozen winner",
    )


def summarize(finalists):
    chosen = np.array([r["builds"][r["winner"]]["test"] for r in finalists], dtype=float)
    originals = np.array([r["builds"][0]["test"] for r in finalists], dtype=float)
    verify(chosen.shape == originals.shape == (27, 24), "Final panel shape")
    draws = np.random.default_rng(75).integers(0, 24, (10000, 24))
    boot = chosen[:, draws].mean(axis=2).T
    means = chosen.mean(axis=1)
    order = np.argsort(-means, kind="stable")
    ranks = np.empty(27, dtype=int)
    ranks[order] = np.arange(1, 28)
    ranking = np.argsort(np.argsort(-boot, axis=1, kind="stable"), axis=1) + 1
    differences = (chosen - originals).mean(axis=0)
    interval = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975]).tolist()
    return dict(
        primary=dict(mean=float(differences.mean()), interval=interval),
        rows=[
            dict(
                rank=int(ranks[i]),
                rank_interval=np.quantile(ranking[:, i], [0.025, 0.975]).tolist(),
                mean=float(means[i]),
                min=min(np.mean(b["test"]) for b in row["builds"]),
                max=max(np.mean(b["test"]) for b in row["builds"]),
                original=float(originals[i].mean()),
                delta=float(means[i] - originals[i].mean()),
            )
            for i, row in enumerate(finalists)
        ],
    )


def report(folder):
    raw = read(folder / "raw.json")
    rows = raw["finalists"]
    verify(len(rows) == 27, "Finalist count")
    ids = shortlist(raw["screen"])
    verify([r["draw"] for r in rows[:24]] == ids, "Retest shortlist")
    for r in rows[:24]:
        verify(
            [m["species"] for m in r["builds"][0]["team"]] == raw["screen"][r["draw"]]["names"],
            "Screen team",
        )
    occupied = {tuple(sorted(m["species"] for m in r["builds"][0]["team"])) for r in rows[:24]}
    prior = read(HERE / "results/p74.json")
    candidates = []
    for group, test in zip(prior["rows"], prior["tests"], strict=True):
        for r, key in zip(group, ("build", "roster", "joint_fixed"), strict=True):
            b = r["candidates"][r["selection"]["winner"]]
            candidates.append((sum(test[key]), r["seed"], r["arm"], b))
    expected = []
    for _, seed, arm, b in sorted(candidates, key=lambda x: -x[0]):
        species = tuple(sorted(m["species"] for m in b["team"]))
        if species not in occupied:
            occupied.add(species)
            expected.append((seed, arm, b))
        if len(expected) == 3:
            break
    for r, (seed, arm, b) in zip(rows[24:], expected, strict=True):
        verify(
            r["draw"] < 0
            and r["prior"] == dict(seed=seed, arm=arm)
            and r["builds"][0]["team"] == b["team"],
            "P74 controls",
        )
    frozen = read(folder / "frozen.json")
    before = [
        dict(r, builds=[{k: v for k, v in b.items() if k != "test"} for b in r["builds"]])
        for r in rows
    ]
    verify(before == frozen, "Changed after freezing")
    for r in rows:
        validate_finalist(r)
    values = [[r["score"]] for r in raw["screen"]] + [
        r["retest"] for r in raw["screen"] if "retest" in r
    ]
    values += [b[k] for r in rows for b in r["builds"] for k in ("select", "test")]
    totals = raw["totals"]
    verify(totals["starts"] == sum(map(len, values)) == 34232, "Starts")
    verify(
        totals["games"] == sum(min(x + 1, 70) for v in values for x in v), "First loss accounting"
    )
    verify(type(totals["caps"]) is int and 0 <= totals["caps"] <= totals["starts"], "Caps")
    return dict(**raw, summary=summarize(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    atomic(args.out, report(args.folder))

"""Decompose P76 species-frequency changes in accepted populations."""

import argparse
from collections import Counter
from pathlib import Path

from pokemon.overnight import HERE, atomic
from pokemon.p53_report import read
from pokemon.p76_analysis import report
from pokemon.scale_audit import verify


def names(build):
    return [m["species"] for m in build["team"]]


def before_edit(child, builds):
    """Recover the aligned species before mutation, even after a lead swap."""
    a, b = names(builds[child["parents"][0]]), names(builds[child["parents"][-1]])
    mapping = child["second_slots"]
    verify(sorted(mapping) == [0, 1, 2], "Invalid second-parent positions")
    mixed = []
    for j, k in enumerate(mapping):
        donor = child["inherited"][j][0]
        verify(donor in (0, 1), "Invalid donor")
        mixed.append((a[j], b[k])[donor])
    verify(len(set(mixed)) == 3, "Duplicate before edit")
    expected = mixed.copy()
    if child["op"] == "species":
        j = child["slot"]
        verify(names(child)[j] not in mixed, "Species replacement")
        expected[j] = names(child)[j]
    elif child["op"] == "lead":
        j = child["slot"]
        expected[0], expected[j] = expected[j], expected[0]
    verify(expected == names(child), "Unrecorded species or order change")
    return mixed


def transition(rows, g):
    old, parent, mixed, new = Counter(), Counter(), Counter(), Counter()
    for r in rows:
        builds = r["candidates"]
        previous, current = r["rounds"][g : g + 2]
        for j in previous["ids"]:
            old.update(names(builds[j]))
        for j in current["ids"]:
            b = builds[j]
            new.update(names(b))
            if j in previous["ids"]:
                parent.update(names(b) * 2)
                mixed.update(names(b))
            else:
                donors = b["parents"]
                verify(
                    len(donors) in (1, 2) and set(donors) <= set(previous["ids"]), "Nonlocal parent"
                )
                for p in (donors[0], donors[-1]):
                    parent.update(names(builds[p]))
                mixed.update(before_edit(b, builds))
    n = sum(len(r["rounds"][g]["ids"]) for r in rows)
    verify(
        sum(old.values()) == sum(mixed.values()) == sum(new.values()) == 3 * n
        and sum(parent.values()) == 6 * n,
        "Species totals",
    )
    return old, parent, mixed, new


def derive(folder):
    recorded = read(HERE / "results/p76.json")
    verify(report(folder) == recorded, "Recount differs from published P76")
    raw = read(folder / "raw.json")
    result = {}
    for i, arm in enumerate(("mate", "clone")):
        rows = [g[i] for g in raw["rows"]]
        stages = [transition(rows, g) for g in range(5)]
        species = sorted({name for stage in stages for counter in stage for name in counter})
        verify(len(species) == 209, "Incomplete catalog")
        result[arm] = {
            name: [[a[name], b[name] / 2, c[name], d[name]] for a, b, c, d in stages]
            for name in species
        }
    return dict(
        revision=raw["revision"],
        runs=len(rows),
        width=len(rows[0]["rounds"][0]["ids"]),
        fields=["before", "parent_credit", "before_edit", "after"],
        arms=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    atomic(args.out, derive(args.folder))

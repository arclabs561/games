"""Independent rejection checks for widened experiment accounting."""

from copy import deepcopy

import pytest

from pokemon.p69_analysis import top
from pokemon.p71_analysis import contrast
from pokemon.p72_analysis import validate_row
from tests.test_pokemon_p71_analysis import fixture as small_fixture


def fixture():
    base = small_fixture()["builds"][0]
    builds = [deepcopy(base)]
    births = []

    def add(stage, arm, parents):
        i = len(builds)
        b = deepcopy(base)
        b["team"][2]["evs"]["hp"] = i
        mask = [[0] * 4, [1] * 4, [0] * 4] if len(parents) == 2 else None
        b.update(parents=parents, slot=2, op="training", inherited=mask, rank=[0, 0])
        diff = [dict(slot=2, block=3, source=None)] if len(parents) == 2 else []
        b["inherited_differences"] = diff
        builds.append(b)
        births.append(
            dict(
                stage=stage,
                arm=arm,
                build=i,
                parents=parents,
                slot=2,
                op="training",
                inherited=mask,
                inherited_differences=diff,
                tournaments=[[0, 2, 3], [1, 2, 3]] if len(parents) == 2 else [],
            )
        )
        return i

    for _ in range(15):
        add(0, "shared", [0])
    pops = {a: [list(range(16))] for a in ("evolved", "random")}
    for g in range(1, 4):
        for arm in pops:
            previous = pops[arm][-1]
            parents = top(builds, previous)[:2] if arm == "evolved" else [0]
            ids = [add(g, arm, parents) for _ in range(15)]
            if arm == "evolved":
                for e in births[-15:]:
                    e["tournaments"] = [previous[:3], previous[1:4]]
            pops[arm].append([previous[0], *ids])
    chosen = {a: [0, *top(builds, set(sum(pops[a], [])) - {0})[:2]] for a in pops}
    select = {str(i): [0] * 3 for ids in chosen.values() for i in ids}
    row: dict = dict(
        i=0,
        builds=builds,
        births=births,
        populations=pops,
        select=select,
        winners=dict(evolved=0, random=0),
        test={"0": [0] * 12},
    )
    panels: dict = {"round-0": [b["rank"] for b in builds[:16]]}
    for g in range(1, 4):
        panels[f"round-{g}"] = [builds[i]["rank"] for a in pops for i in pops[a][g][1:]]
    panels.update(select=list(select.values()), test=list(row["test"].values()))
    row["counts"] = {
        k: dict(starts=sum(map(len, v)), games=sum(x + 1 for scores in v for x in scores), caps=0)
        for k, v in panels.items()
    }
    return row


def test_wide_genealogy_and_budget():
    assert validate_row(fixture()) == ("A", "B", "C")


@pytest.mark.parametrize("damage", ["tournament", "accounting", "inheritance"])
def test_corruption_rejected(damage):
    row = fixture()
    if damage == "tournament":
        row["births"][15]["tournaments"][1][0] = 0
    elif damage == "accounting":
        row["counts"]["round-1"]["starts"] += 2
    else:
        row["births"][15]["inherited_differences"] = []
    with pytest.raises(ValueError):
        validate_row(row)


def test_null_does_not_advance():
    assert not contrast([0] * 12)["advance"]

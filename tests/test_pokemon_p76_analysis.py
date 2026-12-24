"""Check paired resampling and inheritance after edits and lead swaps."""

from copy import deepcopy

import numpy as np

from pokemon.p76_analysis import contrast, contributions


def mon(species, item):
    return dict(
        species=species,
        item=item,
        nature="Hardy",
        gender="M",
        ability="Pressure",
        ivs={"hp": 15},
        evs={"hp": 0},
        moves=["Rest"],
    )


def test_constant_difference_resamples_exactly():
    r = contrast(np.full((28, 24), 2))
    assert r == dict(mean=2.0, interval=[2.0, 2.0], middle=2.0, advance=True)
    assert not contrast(np.zeros((28, 24)))["advance"]


def test_inheritance_respects_mask_alignment_and_final_mutation():
    left = [mon("A", "Lum Berry"), mon("B", "Leftovers"), mon("C", "Sitrus Berry")]
    right = [mon("C", "Lum Berry"), mon("A", "Leftovers"), mon("B", "Sitrus Berry")]
    actual = deepcopy(left)
    actual[1]["item"] = "Sitrus Berry"
    child: dict = dict(
        parents=[0, 1],
        team=actual,
        second_slots=[1, 2, 0],
        inherited=[[0] * 4, [1] * 4, [0] * 4],
        order=None,
        op="training",
        slot=2,
    )
    parents = [dict(team=left), dict(team=right)]
    assert contributions(child, parents) == [0, 1]
    child["team"][1]["item"] = "Shell Bell"
    assert contributions(child, parents) == [0]
    child["team"] = child["team"][::-1]
    child["order"] = [2, 1, 0]
    child["op"] = "lead"
    assert contributions(child, parents) == [0]


def test_species_replacement_cannot_count_as_donor():
    parents = [
        dict(team=[mon("A", "X"), mon("B", "Y"), mon("C", "Z")]),
        dict(team=[mon("D", "X"), mon("E", "Y"), mon("F", "Z")]),
    ]
    child: dict = dict(
        parents=[0, 1],
        team=[mon("G", "X"), mon("B", "Y"), mon("C", "Z")],
        second_slots=[0, 1, 2],
        inherited=[[1] * 4, [0] * 4, [0] * 4],
        order=None,
        op="species",
        slot=0,
    )
    assert contributions(child, parents) == [0]


def test_shared_evaluations_are_counted_once_per_seed_and_panel():
    import pytest

    from pokemon.p76_analysis import account

    panel = {"ids": [0], "scores": {"0": [1, 2]}}
    row = dict(
        rounds=[panel] * 6,
        candidates=[dict(team=["X"], program=None)],
        selection=dict(panel, winner=0),
        test=[1, 2],
    )
    rows = [[row, deepcopy(row)]]
    counts = {
        key: dict(games=5, starts=2, requested=4, caps=0)
        for key in [*(f"round-{j}" for j in range(6)), "select", "test"]
    }
    account(rows, counts)
    rows[0][1]["test"] = [2, 1]
    with pytest.raises(ValueError, match="Shared build outcomes"):
        account(rows, counts)

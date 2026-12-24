"""Verify exact conservation across selection, mixing and species replacement."""

import pytest

from pokemon.overnight import HERE
from pokemon.p53_report import read
from pokemon.transmission import transition


def test_equal_parent_credit_survivor_and_replacement():
    def team(letters):
        return [{"species": x} for x in letters]

    a, b = dict(team=team("ABC")), dict(team=team("DEF"))
    child = dict(
        team=team("AEG"),
        parents=[0, 1],
        inherited=[[0] * 4, [1] * 4, [1] * 4],
        second_slots=[0, 1, 2],
        op="species",
        slot=2,
    )
    row = dict(candidates=[a, b, child], rounds=[dict(ids=[0, 1]), dict(ids=[0, 2])])
    before, twice, mixed, after = transition([row], 0)
    assert [before["A"], twice["A"] / 2, mixed["A"], after["A"]] == [1, 1.5, 2, 2]
    assert [before["F"], twice["F"] / 2, mixed["F"], after["F"]] == [1, 0.5, 1, 0]
    child["op"] = "move"
    with pytest.raises(ValueError, match="Unrecorded"):
        transition([row], 0)


def test_real_archive_conserves_three_slots_and_links_generations():
    record = read(HERE / "results/p76-transmission.json")
    for arm, table in record["arms"].items():
        assert len(table) == 209
        for g in range(5):
            assert all(sum(rows[g][k] for rows in table.values()) == 3 * 28 * 64 for k in range(4))
            if g:
                assert all(rows[g][0] == rows[g - 1][3] for rows in table.values())
            if arm == "clone":
                assert all(rows[g][1] == rows[g][2] for rows in table.values())
    assert record["arms"]["mate"]["Latios"][-1] == [333, 486.5, 493, 449]

import json

import pytest

from pokemon.overnight_audit import rank, result


def test_later_round_tie_can_change_the_survivor():
    # Prior standings favor entry 2. Entry 0 ties it at the cutoff.
    actual, planned = rank([1, 2, 0, 3], [12, 13, 12, 11])
    assert actual[:2] == [1, 2]
    assert planned[:2] == [1, 0]
    assert rank([0, 1, 2, 3], [12, 13, 12, 11]) == (planned, planned)


def test_recount_alternates_and_rejects_corruption():
    game = [0, False, "p2", "m1m1,m1s3,m1m1,m1m1,s2-,m2m4,s3-,m1m3,m1s2,m1m1", []]
    assert result(game, 0) == 0
    with pytest.raises(ValueError, match="side"):
        result(game, 1)
    game[0] = 1
    assert result(game, 1) == 1
    game[1] = True
    with pytest.raises(ValueError, match="winner"):
        result(game, 1)
    game[:3] = [0, True, ""]
    assert result(game, 1) == 0
    game[3] = "m7s3"
    with pytest.raises(ValueError, match="trace"):
        result(game, 1)


def test_prefix_counts_are_consistent():
    from pathlib import Path

    from pokemon.overnight_audit import __file__ as script

    record = json.loads((Path(script).parent / "results/p9-audit.json").read_text())
    assert record["pairs"] == 100
    assert record["games"] == record["races"] * (64 * 15 + 32 * 31 + 16 * 62 + 8 * 125)
    assert sum(record["changed_cutoffs_by_round"].values()) == record["different_cutoffs"]
    assert record["examples"][0] == [1, 10, "evolution", 0, 35, 220]
    assert record["immune_openers"] == sum(record["immune_by_side"].values())

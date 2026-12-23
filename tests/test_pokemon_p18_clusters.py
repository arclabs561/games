import copy

import pytest

from pokemon.p18_clusters import analyze


def row(seed=1, move="Surf", outcomes=(1, 0, 1)):
    return dict(
        seed=seed,
        arm="simple",
        team=[dict(species="A", moves=[move, "Ice Beam"]), dict(species="B"), dict(species="C")],
        program=[],
        outcomes=list(outcomes),
        base_outcomes=[1, 0, 0],
        openings=["move 1"] * 3,
    )


def test_commands_decode_moves_and_exact_clusters():
    a = row()
    b = row(2, "Thunderbolt")
    c = row(3)
    report = analyze([a, b, c])
    assert report["clusters"] == [[0, 2], [1]]
    assert report["pairs"][0]["opening_disagreements"] == 3
    assert report["alternatives"][0]["nearest"] == 2


def test_equal_rate_can_hide_complementary_outcomes():
    report = analyze([row(), row(2, outcomes=(0, 1, 1))])
    pair = report["pairs"][0]
    assert pair["outcome_disagreements"] == 2
    assert pair["a_only"] == pair["b_only"] == pair["both_win"] == 1
    assert report["members"][0]["wins"] == report["members"][1]["wins"] == 2


def test_invalid_alignment_and_no_mutation():
    a = row()
    original = copy.deepcopy(a)
    analyze([a])
    assert a == original
    b = row(2)
    b["openings"].pop()
    with pytest.raises(ValueError, match="Unaligned"):
        analyze([a, b])
    with pytest.raises(ValueError, match="Duplicate"):
        analyze([a, a])
    assert analyze([])["pairs"] == []

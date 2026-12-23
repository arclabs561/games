import pytest

from pokemon.p63 import summarize


def test_incomplete_depth_is_not_reported_as_depth_two():
    rows = [
        dict(
            panel=p,
            index=i,
            baseline=dict(win=0, cap=0),
            oracle=dict(win=1, cap=0),
            baseline_choice="move 1",
            search=dict(choice="move 2", completedDepth=2, nodes=100),
            shallow_search=dict(completedDepth=1, nodes=36),
        )
        for p in range(8)
        for i in range(32)
    ]
    assert summarize(rows)["nodes"] == 256 * 136
    rows[0]["search"]["completedDepth"] = 1
    with pytest.raises(ValueError, match="complete"):
        summarize(rows)

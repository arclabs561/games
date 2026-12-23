import pytest

from pokemon.p59 import summarize


def test_paired_summary_retains_match_denominator():
    rows = [
        dict(
            panel=p,
            index=i,
            baseline=dict(win=int(i < 16), cap=0),
            oracle=dict(win=int(i < 20), cap=0),
            baseline_choice="move 1",
            search=dict(choice="move 2", completedDepth=1, nodes=512),
        )
        for p in range(8)
        for i in range(32)
    ]
    result = summarize(rows)
    assert result["baseline_wins"] == 128
    assert result["oracle_wins"] == 160
    assert result["gain"] == 0.125
    assert result["helped"] == 32 and result["hurt"] == 0
    assert result["nodes"] == 256 * 512
    assert result["interval"][0] <= 0.125 <= result["interval"][1]
    with pytest.raises(ValueError, match="256"):
        summarize(rows[:-1])

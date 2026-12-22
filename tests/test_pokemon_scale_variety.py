import numpy as np
import pytest

from pokemon.scale_variety import paired_counts, summarize


def test_any_slot_counts_and_disjoint_arms():
    data = np.zeros((1, 2, 97, 3), dtype=np.uint8)
    data[0, 0] = [0, 1, 2]
    data[0, 1] = [2, 1, 3]
    rows = [
        dict(seed=1, generation=1, arm=a, champion=[[n] for n in names])
        for a, names in [("evolution", "ABC"), ("control", "CBD")]
    ]
    r = summarize(list("ABCD"), data.tobytes(), 1, rows)
    assert r["combined"]["species"]["C"] == dict(
        entries=128, kept=64, wins=2, slots=[1, 0, 1], seeds=1
    )
    assert r["combined"]["leads"] == 2
    assert r["control"]["species"]["A"]["wins"] == 0
    assert r["combined"]["distinct"] == [4, 4, 4]
    with pytest.raises(ValueError, match="Winner differs"):
        summarize(
            list("ABCD"),
            data.tobytes(),
            1,
            rows[:1] + [dict(rows[1], champion=rows[0]["champion"])],
        )


def test_sibling_totals_are_cumulative():
    first = dict(near=dict(pairs=1, preferred=12, alternative=9))
    second = dict(near=dict(pairs=3, preferred=30, alternative=30))
    r = paired_counts([first, second])["near"]
    assert r["points"] == 0
    assert [v["points"] for v in r["by_seed"]] == [20, -10]
    with pytest.raises(ValueError, match="cumulative"):
        paired_counts([second, first])

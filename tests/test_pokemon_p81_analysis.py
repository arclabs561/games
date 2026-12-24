import pytest

from pokemon.p81_analysis import summarize


def scores():
    return [[10] * 1024 for _ in range(774)]


def test_null_ignores_reference_and_unselected_orders():
    rows = scores()
    rows[-1] = [70] * 1024
    rows[1] = [70] * 1024
    result = summarize(rows, [0] * 128)
    assert result["primary"] == dict(
        mean=0,
        interval=[0, 0],
        p=1,
        middle=0,
        advance=False,
        longer=0,
        equal=1024,
        shorter=0,
    )
    assert result["changed_orders"] == 0
    assert len(result["per_trio"]) == 129


def test_unchanged_finalists_are_included_in_the_average():
    rows = scores()
    for i in range(64):
        rows[6 * i + 1] = [14] * 1024
    result = summarize(rows, [1] * 64 + [0] * 64)
    assert result["primary"]["mean"] == 2
    assert result["primary"]["interval"] == [2, 2]
    assert result["primary"]["middle"] == 2
    assert result["primary"]["advance"]
    assert result["primary"]["p"] == 1 / 100001
    assert result["selected_mean"] == 12
    assert result["original_mean"] == 10
    assert result["changed_orders"] == 64


@pytest.mark.parametrize("bad", [True, 1.5, -1, 71])
def test_invalid_scores(bad):
    rows = scores()
    rows[0][0] = bad
    with pytest.raises(ValueError, match="774 by 1024"):
        summarize(rows, [0] * 128)


def test_invalid_dimensions_and_picks():
    with pytest.raises(ValueError, match="774 by 1024"):
        summarize(scores()[:-1], [0] * 128)
    for picks in ([0] * 127, [True] * 128, [6] * 128):
        with pytest.raises(ValueError, match="permutation indices"):
            summarize(scores(), picks)

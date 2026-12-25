"""P107 pairing and run-cluster uncertainty invariants."""

from pokemon.p107 import choose, summarize


def test_identical_pool_choice_is_independent_of_enumeration_order():
    from tests.test_pokemon_p101_ops import configured, starting

    row = starting(configured())
    options = row["candidates"][:4]
    for i in range(10):
        assert choose(options, options[0], str(i)) == choose(
            list(reversed(options)), options[0], str(i)
        )
    assert choose([], options[0], "empty") == options[0]["team"]


def test_uncertainty_groups_correlated_pairs_by_original_run():
    rows = [
        dict(run=i, positional=dict(test=[5] * 4), expanded=dict(test=[i] * 4))
        for i in range(1, 9)
        for _ in range(33)
    ]
    result = summarize(rows)
    assert result["mean"] == -0.5
    assert result["runs"] == [-4, -3, -2, -1, 0, 1, 2, 3]
    assert result["interval"][0] < -1 and result["interval"][1] > 0

import numpy as np

from pokemon.evolve import exam


def test_no_source_of_opponents_is_on_both_sides():
    rivals = [(f"human-{k // 4}", k) for k in range(40)] + [
        (f"search-{k // 8}", k) for k in range(64)
    ]
    one, other = exam.halves(rivals, np.random.default_rng(0))
    assert not {n for n, _ in one} & {n for n, _ in other}
    assert len(one) + len(other) == len(rivals)
    for side in (one, other):
        assert {n.split("-")[0] for n, _ in side} == {"human", "search"}


def test_humans_and_searches_count_equally():
    # Ten human sources that every team beats, and two searches that no team beats.
    sources = [f"human-{k}" for k in range(10)] + ["search-0", "search-1"]
    table = np.tile([1.0] * 10 + [0.0] * 2, (3, 1))
    mean, draws = exam.spread(table, sources, np.random.default_rng(0), 50)
    assert mean == 0.5
    np.testing.assert_allclose(draws, 0.5)


def test_a_team_plays_both_sides_of_the_same_battle():
    class Fake:
        def ask(self, asks):
            # The side with the larger number wins. Whoever sits first wins a tie.
            return [
                dict(ok=[[float(g["team"] >= g["rival"]), 9, 0] for g in q["games"]]) for q in asks
            ]

    found = exam.rates(Fake(), "r", "p", [1, 2, 3], [("human-a", 2), ("search-b", 0)], 30,
                       np.random.default_rng(0))  # fmt: skip
    np.testing.assert_array_equal(found, [[0, 1], [0.5, 1], [1, 1]])

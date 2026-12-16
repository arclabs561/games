"""The published grid example can be checked without adopting its strategy."""

from itertools import product

from mastermind.mastermind import score


def test_goddard_grid_example_and_its_first_deduction():
    codes = list(product(range(1, 7), repeat=4))
    history = [
        ((1, 1, 1, 1), (0, 0), 625),
        ((1, 2, 2, 2), (2, 0), 48),
        ((3, 2, 3, 3), (2, 0), 12),
        ((4, 4, 2, 4), (0, 1), 4),
        ((3, 5, 5, 5), (0, 1), 1),
    ]
    for guess, reply, remaining in history:
        codes = [c for c in codes if score(c, guess) == reply]
        assert len(codes) == remaining
        if guess == (1, 2, 2, 2):
            assert all(c[0] != 2 and c.count(2) == 2 for c in codes)
    assert codes == [(6, 2, 3, 2)]

from fractions import Fraction

from pokemon.endgame import win


def test_hit_critical_and_inclusive_ko():
    rolls = [[10] * 16, [20] * 16]
    assert win(rolls, 10, 100) == 1
    assert win(rolls, 10, 80) == Fraction(4, 5)
    assert win(rolls, 20, 80) == Fraction(1, 20)
    assert win(rolls, 21, 100) == 0
    assert win([list(range(16)), [30] * 16], 8, 100) == Fraction(17, 32)

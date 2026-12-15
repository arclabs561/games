"""Changing attack frequencies can change the best typing at an exact boundary."""

import json
from fractions import Fraction

from pokemon.defense import OUT, envelope, findings, ground_lines, winners


def test_all_generation_seven_typings_obey_the_two_line_proof():
    lines = ground_lines()
    fairy, flying = ("fairy", "steel"), ("flying", "steel")
    assert len(lines) == 146
    assert lines[fairy] == (Fraction(53, 4), 2)
    assert lines[flying] == (Fraction(27, 2), 0)
    # Every other line starts strictly above the constant Flying/Steel line
    # and has nonnegative slope. It can never enter the lower envelope.
    for t, (a, b) in lines.items():
        assert b >= 0
        if t not in (fairy, flying):
            assert a >= Fraction(57, 4) > lines[flying][0]
    assert winners(lines, Fraction(1, 16)) == (fairy,)
    assert winners(lines, Fraction(1, 8)) == (fairy, flying)
    assert winners(lines, Fraction(1, 4)) == (flying,)
    assert envelope(lines) == [
        (Fraction(0), Fraction(1, 8), (fairy,), (fairy,)),
        (Fraction(1, 8), None, (flying,), (fairy, flying)),
    ]
    assert findings() == json.loads(OUT.read_text())


def test_exact_crossings_keep_a_third_winner_and_persistent_ties():
    # A and C cross at 3/2, but B already beats both at that point.
    # B and its copy tie throughout the interval from 1 to 2.
    lines = {
        "A": (Fraction(0), Fraction(2)),
        "B": (Fraction(1), Fraction(1)),
        "copy": (Fraction(1), Fraction(1)),
        "C": (Fraction(3), Fraction(0)),
    }
    assert envelope(lines) == [
        (Fraction(0), Fraction(1), ("A",), ("A",)),
        (Fraction(1), Fraction(2), ("B", "copy"), ("A", "B", "copy")),
        (Fraction(2), None, ("C",), ("B", "copy", "C")),
    ]

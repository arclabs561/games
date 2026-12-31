"""What a program does more or less often than good ones, from choices in the same recorded positions."""

import json

import pytest

from pokemon.evolve import apart

SWITCH = dict(kind="switch", to=1)
HIT = dict(kind="move", type="Fire", attack=True, damage=0.4, accuracy=0.9, inflicts="none")
BURN = dict(kind="move", type="Fire", attack=False, damage=0, accuracy=0.9, inflicts="burn")
# Which action a program takes in how many of the first positions, and in all others the attack.
HITS, SWITCHES, BURNS = 0, 1, 2


@pytest.fixture
def habits(tmp_path):
    free = [dict(forced=False, actions=[HIT, SWITCH, BURN])] * 100
    # Nobody is told of a choice that had to be a switch.
    battles = [free[:50], [dict(forced=True, actions=[SWITCH, SWITCH])] * 40, free[50:]]
    file = tmp_path / "positions.json"
    file.write_text(json.dumps(battles))
    return apart.Habits(file)


def chooses(switches: int = 0, burns: int = 0, forced: int = 0) -> list[int]:
    mine = [SWITCHES] * switches + [BURNS] * burns + [HITS] * (100 - switches - burns)
    return mine[:50] + [forced] * 40 + mine[50:]


GOOD = [chooses(20 + k, 10 + k) for k in range(8)]


def test_a_habit_outside_the_range_of_all_good_ones_is_told_with_that_range(habits):
    told = habits.told(chooses(45, 12), GOOD)
    (line,) = [x for x in told.splitlines() if x.startswith("- a switch")]
    assert line == "- a switch by its own will: 45% (20 to 27, 100 positions)"
    # What it attacks less for that is told as well, and the farthest comes first.
    assert "- the attack that does most: 43% (56 to 70, 100 positions)" in told
    assert told.index("a switch") < told.index("does most") and "burn" not in told


def test_nothing_is_said_within_the_range_or_just_outside(habits):
    for mine in (chooses(22, 12), chooses(29, 12, forced=1)):
        told = habits.told(mine, GOOD)
        assert "\n- " not in told and "In none of" in told


def test_a_fact_that_all_moves_have_only_repeats_how_often_it_switches(habits):
    assert "accuracy" not in habits.told(chooses(90), GOOD)


def test_a_rare_position_says_nothing(tmp_path):
    few = apart.ENOUGH - 1
    file = tmp_path / "positions.json"
    file.write_text(json.dumps([[dict(forced=False, actions=[HIT, SWITCH])] * few]))
    told = apart.Habits(file).told([SWITCHES] * few, [[HITS] * few] * 8)
    assert "\n- " not in told


def test_the_good_ones_are_the_best_rated_that_differ(habits):
    does = {k: chooses(k) for k in range(12)} | {12: chooses(11), 13: None}
    ratings = {k: float(k) for k in does}
    # 13 has no choices, 12 chooses as 11 does, and 9 is asked about.
    assert apart.good(9, does, ratings) == [does[k] for k in (12, 10, 8, 7, 6, 5, 4, 3)]
    # A copy of the program itself is nobody else.
    others = apart.good(9, does | {13: does[9]}, ratings)
    assert others and does[9] not in others
    assert apart.good(3, {k: does[k] for k in range(8)}, ratings) is None

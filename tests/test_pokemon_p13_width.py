import random

import pytest

from pokemon.p13_width import CAP, WIDTHS, contrast, entrants, race


@pytest.mark.parametrize("width,generations", WIDTHS.items())
def test_equal_budgets_and_tie_selection(width, generations):
    teams = list(range(width))
    spent = 0

    def play(active, start, n):
        nonlocal spent
        spent += len(active) * n
        return [[[0, False, ""]] * n for _ in active]

    keep, winner, result = race(teams, play, "fixture")
    assert len(keep) == width // 2
    assert winner in keep
    assert spent * generations == 1048576
    assert len(result["wins"]) == width
    assert CAP == 21012480


def test_neighborhood_bounded():
    class Box:
        def draw(self, rng):
            return -1

        def change(self, parent, rng):
            return parent

        def cross(self, parent, group, rng, profiles, mode):
            assert len(group) <= 32
            return parent, group[0]

    parents = list(range(2048))
    result = entrants(Box(), parents, 4096, random.Random(0))
    assert len(result) == 4096
    assert result[:2048] == parents
    assert result[2048:2560] == [-1] * 512


def test_width_contrast_preserves_pairs_and_direction():
    result = contrast([{str(w): {"wins": (512 if w == 1024 else 768)} for w in WIDTHS}] * 5)
    assert result["interval"] == [-0.25, -0.25]
    assert result["paired"] == [-0.25] * 5

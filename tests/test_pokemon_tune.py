import numpy as np
import pytest

from pokemon.evolve import battles, tune

SOURCE = (battles.HERE / "general/race.js").read_text()
PLACES = tune.genes(SOURCE)


def test_no_move_gives_the_same_program():
    same = tune.build(SOURCE, PLACES, np.zeros(len(PLACES)))
    numbers = [[float(x) for x in tune.NUMBER.findall(s)] for s in (SOURCE, same)]
    assert numbers[0] == numbers[1]
    assert tune.NUMBER.sub("N", same) == tune.NUMBER.sub("N", SOURCE)


def test_a_move_changes_only_its_own_number():
    moves = np.zeros(len(PLACES))
    moves[3] = np.log(2)
    a, b = (tune.NUMBER.findall(s) for s in (SOURCE, tune.build(SOURCE, PLACES, moves)))
    changed = [(float(x), float(y)) for x, y in zip(a, b, strict=True) if float(x) != float(y)]
    old = float(SOURCE[slice(*PLACES[3])])
    assert changed == [(old, pytest.approx(2 * old))]


def test_numbers_in_comments_are_no_genes():
    source = "const a = 0.5; // 0.25 of the time\n"
    assert [source[a:b] for a, b in tune.genes(source)] == ["0.5"]

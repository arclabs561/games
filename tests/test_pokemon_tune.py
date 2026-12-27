import re

import numpy as np

from pokemon.evolve import battles, tune

SOURCE = (battles.HERE / "programs/final.js").read_text()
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
    assert changed == [(0.7, 1.4)]


def test_rules_of_the_game_are_not_genes():
    changed = tune.build(SOURCE, PLACES, np.ones(len(PLACES)))
    for fact in (r'"par" \? 0\.25', r"\? 0\.25 : 0\.125\) : 0\.0625", r"0\.92\b", r"\) x \*= 1\.5"):
        assert len(re.findall(fact, changed)) == len(re.findall(fact, SOURCE)) > 0, fact


def test_a_gene_stays_a_gene_when_it_drifts_next_to_a_fact():
    source = (
        'function choose() {\n  a = 0.5 * b;\n  c = 0.92 * d;\n  e = x === "par" ? 0.7 : 1;\n}\n'
    )
    assert [source[a:b] for a, b in tune.genes(source)] == ["0.5", "0.7"]
    drifted = tune.build(source, tune.genes(source), np.log([0.92 / 0.5, 0.25 / 0.7]))
    assert [drifted[a:b] for a, b in tune.genes(drifted)] == ["0.9200", "0.2500"]

"""Replay the witness through the game engine and test its finite obstruction."""

import json
import subprocess
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import pytest

from egyptian_ratscrew import full_deck as witness
from egyptian_ratscrew import termination as game


@pytest.fixture(scope="module")
def loop():
    return witness.replay()


def test_record():
    assert json.loads(Path(witness.__file__).with_suffix(".json").read_text()) == witness.results()
    figure = Path(witness.__file__).parent / "figures" / "full-deck.svg"
    assert figure.read_text() == witness.drawing()


def test_independent_rules_engine(loop):
    ranks = "".join(witness.HANDS)
    # Distinct large integers prevent ordinary slaps while retaining identities.
    tagged = [i + 100 if rank == "C" else rank for i, rank in enumerate(ranks)]
    cut = len(witness.HANDS[0])
    state = initial = game.start((tagged[:cut], tagged[cut:]))
    observed = set()
    trick_lengths, last_pickup = [], 0
    for played in range(1, loop.plays + 1):
        assert not game.ended(state)
        card = state.hands[state.player][0]
        for prev in state.pile[-2:]:
            if isinstance(card, int) and isinstance(prev, int):
                observed.add(tuple(sorted((card - 100, prev - 100))))
        [(winner, state)] = game.moves(state)
        assert winner is None
        if not state.pile:
            trick_lengths.append(played - last_pickup)
            last_pickup = played
        if played < loop.plays:
            assert state != initial
    assert state == initial
    assert observed == loop.edges
    assert len(trick_lengths) == loop.tricks
    assert trick_lengths[: len(loop.pattern_lengths)] == list(loop.pattern_lengths)


def test_every_possible_four_copies(loop):
    """Each compatible rank group consumes one helper per three ring cards."""
    count = 0
    for group in combinations(sorted(loop.ordinary), 4):
        if not any(pair in loop.edges for pair in combinations(group, 2)):
            count += 1
            assert len(set(group) & set(witness.RING)) <= 3 * len(set(group) & set(witness.HELPERS))
    assert count == 3063
    assert len(witness.RING) > 3 * len(witness.HELPERS)


def test_rejects_missing_conflict(loop):
    pair = tuple(sorted(witness.RING[:2]))
    damaged = replace(loop, edges=loop.edges - {pair})
    with pytest.raises(ValueError, match="ring conflict"):
        witness.verify(damaged)


def test_rejects_bad_helpers(loop):
    with pytest.raises(ValueError, match="outside card"):
        witness.verify(loop, helpers=(3, 22, 1))


def test_rejects_repeated_cards(loop):
    with pytest.raises(ValueError, match="distinct helpers"):
        witness.verify(loop, helpers=(3, 3, 40))


def test_rejects_truncated_replay():
    with pytest.raises(ValueError, match="play limit"):
        witness.replay(limit=38)


def test_verifier_still_rejects_under_optimized_python():
    code = """
from dataclasses import replace
from egyptian_ratscrew.full_deck import replay, verify, RING
loop = replay()
try:
    verify(replace(loop, edges=loop.edges - {tuple(sorted(RING[:2]))}))
except ValueError:
    pass
else:
    raise SystemExit('invalid certificate accepted')
"""
    subprocess.run([sys.executable, "-O", "-c", code], check=True)

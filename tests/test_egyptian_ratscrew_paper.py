"""Check the paper's exact record and the symmetry that its hand proof uses."""

import json
from itertools import permutations
from pathlib import Path

import pytest

from egyptian_ratscrew import paper
from egyptian_ratscrew import termination as game


def test_exact_record():
    assert json.loads(Path(paper.__file__).with_suffix(".json").read_text()) == paper.results()


@pytest.mark.parametrize("ranks", list(permutations((3, 5, 6, 7))))
@pytest.mark.parametrize("leader", [0, 1])
@pytest.mark.parametrize("winner", [0, 1])
def test_renamed_returns(ranks, leader: int, winner: int):
    a, b, c, d = ranks
    hands: list[tuple[game.Card, ...]] = [("J", a), (b, c, "J", d)]
    hands[leader] = (2, *hands[leader])
    s = game.State(tuple(hands), (2, 4), leader, None, 0)
    s = dict(game.moves(s))[winner]
    for _ in range((35, 57)[winner] - 1):
        assert not game.ended(s)
        ((who, s),) = game.moves(s)
        assert who is None
    assert not game.ended(s)
    assert game._next_card(s) == 2 and s.pile == (2, 4)
    assert s.challenger is None and {who for who, _ in game.moves(s)} == {0, 1}
    remaining = list(s.hands)
    remaining[s.player] = remaining[s.player][1:]
    expected = [(b, c, "J", d), ("J", a)] if winner == 0 else [(a, b, "J", c), ("J", d)]
    assert remaining == expected

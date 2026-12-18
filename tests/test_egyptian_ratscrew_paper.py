"""Check the paper's exact record and the symmetry that its hand proof uses."""

import json
from itertools import permutations, product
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


def test_three_player_proof_uses_the_piles_actually_collected():
    state = game.start([("J", 4, 5), (2, "J", 6), (3, "J", 7)])
    piles = []
    boundaries = []
    for _ in range(20):
        pile = state.pile + (state.hands[state.player][0],)
        ((slapper, state),) = game.moves(state)
        assert slapper is None
        if not state.pile:
            piles.append(pile)
            boundaries.append(state)
    assert piles[:4] == [("J", 2), (4, "J", 3), (6, "J", 5), (7, "J", 4)]
    assert boundaries[3].hands == ((2, 7, "J", 4), ("J", 3), (6, "J", 5))
    assert boundaries[-1] == boundaries[0]
    root = Path(__file__).resolve().parents[1]
    for name in (
        "QUESTIONS.md",
        "egyptian_ratscrew/README.md",
        "egyptian_ratscrew/egyptian_ratscrew.typ",
    ):
        text = (root / name).read_text()
        for pile in piles[1:4]:
            assert " ".join(map(str, pile)) in text, name
        assert "7 J 2" not in text, name


@pytest.mark.parametrize(("ranks", "expected"), [((2, 3), 0), ((2, 3, 4), 36)])
def test_repeated_ranks_avoid_slaps_exactly_when_both_triangles_have_three_colors(ranks, expected):
    survivors = 0
    for a, b, c, d, e, f in product(ranks, repeat=6):
        state = game.start([("J", a, b), (c, "J", d), (e, "J", f)])
        after_opening = None
        survived = False
        for laid in range(20):
            choices = game.moves(state)
            if len(choices) != 1:
                break
            ((slapper, state),) = choices
            assert slapper is None
            if laid == 1:
                after_opening = state
        else:
            assert state == after_opening
            survivors += 1
            survived = True
        assert survived == (len({a, e, f}) == len({b, c, d}) == 3)
    assert survivors == expected

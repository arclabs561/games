"""Replay the two decisions in the nine-card proof, with either player laying the 2."""

from itertools import pairwise
from pathlib import Path

import pytest

from egyptian_ratscrew import termination as game
from egyptian_ratscrew.traps import NEVER_ENDS

NOTE = (Path(game.__file__).parent / "nine-cards.md").read_text()


def test_opening():
    s = game.start(NEVER_ENDS)
    for card in "J223456J72J324":
        assert not game.ended(s) and str(game._next_card(s)) == card
        ((winner, s),) = game.moves(s)
        assert winner is None
    assert s == game.State(((2, "J", 3), (5, 6, "J", 7)), (2, 4), 0, None, 0)


@pytest.mark.parametrize("leader", [0, 1])
@pytest.mark.parametrize("winner", [0, 1])
def test_both_returns(leader, winner):
    # Seat 0 will be short once the last 2 is down, whichever player lays it.
    hands: list[tuple[game.Card, ...]] = [("J", 3), (5, 6, "J", 7)]
    hands[leader] = (2, *hands[leader])
    s = game.State(tuple(hands), (2, 4), leader, None, 0)
    s = dict(game.moves(s))[winner]
    prefix = ("Short wins", "Long wins")[winner]
    line = next(line for line in NOTE.splitlines() if line.startswith(prefix))
    cards = line.removeprefix(prefix).replace(" ", "")
    assert len(cards) == (35, 57)[winner]
    for card in cards[:-1]:
        assert not game.ended(s) and str(game._next_card(s)) == card
        ((who, s),) = game.moves(s)
        assert who is None
    assert not game.ended(s) and str(game._next_card(s)) == cards[-1] == "2"
    assert s.pile == (2, 4) and s.challenger is None
    a, b, c, d = (3, 5, 6, 7) if winner == 0 else (7, 3, 5, 6)
    assert s.hands[s.player][0] == 2
    remaining = list(s.hands)
    remaining[s.player] = remaining[s.player][1:]
    assert remaining == [(b, c, "J", d), ("J", a)]
    assert {who for who, _ in game.moves(s)} == {0, 1}


@pytest.mark.parametrize(
    "winners, gaps",
    [((0, 0), (35, 57)), ((0, 1), (35, 35)), ((1, 0), (57, 57)), ((1, 1), (57, 35))],
)
def test_two_gaps_from_the_first_sandwich(winners, gaps):
    s = game.start(NEVER_ENDS)
    for _ in range(14):
        ((_, s),) = game.moves(s)
    for winner, expected in zip(winners, gaps, strict=True):
        s = dict(game.moves(s))[winner]
        for gap in range(1, expected + 1):
            assert not game.ended(s)
            branches = dict(game.moves(s))
            if gap == expected:
                assert set(branches) == {0, 1}
            else:
                assert set(branches) == {None}
                s = branches[None]


def test_run_of_four_escape(monkeypatch):
    basic = game.slappable

    def can_slap(pile):
        ranks = [11 if card == "J" else card for card in pile[-4:]]
        return basic(pile) or (
            len(ranks) == 4 and {b - a for a, b in pairwise(ranks)} in ({1}, {-1})
        )

    monkeypatch.setattr(game, "slappable", can_slap)
    s = game.start(NEVER_ENDS)
    for i, card in enumerate("J223456J76JJ27", 1):
        assert not game.ended(s) and str(game._next_card(s)) == card
        choices = dict(game.moves(s))
        assert set(choices) == ({0, 1} if i in (6, 12) else {None})
        s = choices[0 if i in (6, 12) else None]
    assert game.ended(s) and s.hands[1] == () and s.pile == (2, 7)
    assert len(dict(game.moves(s))[0].hands[0]) == 9

"""Independent formation oracle, turn boundaries and complete deals."""

from collections import Counter
from itertools import combinations, product
from random import Random

import pytest

from battle_line.agent import baseline, greedy
from battle_line.game import Flag, Game, Move
from battle_line.rules import TACTICS, TROOPS, VALUE, best, won
from battle_line.sim import play


def plain(cards: tuple[str, ...], fog: bool = False):
    values = sorted(int(c[1:]) for c in cards)
    flush = len({c[0] for c in cards}) == 1
    run = all(b - a == 1 for a, b in zip(values, values[1:], strict=False))
    kind = 4 if flush and run else 3 if len(set(values)) == 1 else 2 if flush else 1 if run else 0
    return (0 if fog else kind, sum(values))


def test_all_troop_triples():
    for cards in combinations(TROOPS, 3):
        assert best(cards) == plain(cards)


def test_completion_oracle():
    rng = Random(62)
    options = {
        "Alexander": TROOPS,
        "Cavalry": tuple(c for c in TROOPS if VALUE[c] == 8),
        "Shields": tuple(c for c in TROOPS if VALUE[c] <= 3),
    }
    for size, fog in product((3, 4), (True, False)):
        for _ in range(80):
            need = rng.randrange(size + 1)
            wild = tuple(rng.sample(list(options), rng.randrange(min(size - need, 2) + 1)))
            n = size - need - len(wild)
            deal = rng.sample(TROOPS, n + 5)
            fixed = tuple(deal[:n])
            pool = deal[n:]
            expected = max(
                plain(fixed + extra + choices, fog)
                for extra in combinations(pool, need)
                for choices in product(*(options[c] for c in wild))
            )
            assert best(fixed + wild, pool, size, fog) == expected


def place(g: Game, p: int, i: int, *cards: str):
    for c in cards:
        g.player = p
        g._put(i, c)
        g.turn += 1
    g.player = 0


def test_hidden_ten_and_breakthrough():
    g = Game()
    place(g, 0, 2, "R7", "R8", "R9")
    place(g, 1, 2, "B8", "B9")
    g.flags[:2] = [Flag(owner=0), Flag(owner=0)]
    g.hands[0] = ["B10"]
    assert not list(g.claims())
    g.step(Move("B10", 3))
    g.step(Move("claim", 2))
    assert g.winner == 0 and not g.legal()
    with pytest.raises(ValueError):
        g.step(Move("done"))
    assert won((1, 0, 1, 0, 1, 0, 1, 0, 1), 1)


def test_tie_and_advanced_timing():
    g = Game(advanced=True)
    place(g, 1, 0, "B1", "B2", "B3")
    place(g, 0, 0, "R1", "R2", "R3")
    assert g.legal() == (Move("done"),)
    g.step(Move("done"))
    g.step(g.legal()[0])
    assert g.phase == "draw"
    g.step(Move("troop"))
    g.step(Move("claim", 0))
    g.step(Move("done"))
    assert all(m.target != 0 and m.source != 0 for m in g.legal())


def test_scout_order_and_budget():
    g = Game()
    g.hands[0][0] = "Scout"
    g.decks[1].remove("Scout")
    g.step(Move("Scout"))
    for deck in ("troop", "tactic", "troop"):
        g.step(Move(deck))
    a, b = g.hands[0][:2]
    g.step(Move(a))
    g.step(Move(b))
    g.step(Move("done"))
    assert g.decks[0][-2:] == [a, b] and len(g.hands[0]) == 7 and g.player == 1
    g.player = 0
    g.hands[0] = ["Alexander", "Darius"]
    assert g.legal() == (Move("pass"),)
    g.played[1] = 1
    g.step(Move("Alexander", 0))
    g.played[1] = 2
    assert list(g.plays()) == [Move("pass")]


def test_guile():
    g = Game()
    place(g, 1, 0, "Mud", "B5", "B6", "B7", "B1")
    place(g, 0, 0, "R2", "R3", "R4", "R10")
    g.hands[0] = ["Deserter", "Traitor", "Redeploy"]
    assert Move("Traitor", 1, 0, "Mud") not in g.legal()
    assert Move("Redeploy", 2, 0, "B1") not in g.legal()
    g.step(Move("Deserter", -1, 0, "Mud"))
    assert set(g.discards) == {"Deserter", "B1", "R10", "Mud"}
    assert g.flags[0].size == 3
    for card, subject, target in [("Traitor", "B7", 2), ("Redeploy", "B7", 3)]:
        g.phase = "play"
        g.played[1] += 1
        g.step(Move(card, target, 0 if card == "Traitor" else 2, subject))
        assert g.flags[target].sides[0] == ("B7",)


def test_view_independent_of_hidden_deal():
    g = Game()
    v, moves = g.view(), g.legal()
    g.hands[1][0], g.decks[0][-1] = g.decks[0][-1], g.hands[1][0]
    g.decks[1].reverse()
    assert (v, moves) == (g.view(), g.legal())
    assert greedy(v, moves) == greedy(g.view(), g.legal())


@pytest.mark.parametrize("advanced,tactics", list(product((False, True), repeat=2)))
def test_complete(advanced: bool, tactics: bool):
    for seed in range(4):
        g = Game(seed, advanced=advanced, tactics=tactics)
        players = (baseline(seed), greedy)
        expected = Counter(TROOPS + (TACTICS if tactics else ()))
        while g.winner is None and g.turn <= 200:
            g.step(players[g.player](g.view(), g.legal()))
            assert (
                Counter(
                    sum(g.hands + g.decks, [])
                    + g.discards
                    + [c for f in g.flags for c in f.cards()]
                )
                == expected
            )
            assert abs(g.played[0] - g.played[1]) <= 1
            assert all(len(side) <= f.size for f in g.flags for side in f.sides)
        assert g.winner is not None and won(tuple(f.owner for f in g.flags), g.winner)
        replay = play(baseline(seed), greedy, seed=seed, advanced=advanced, tactics=tactics)
        assert replay.view() == g.view()


def test_forced_pass_cycle_is_not_a_win():
    g = play(baseline(110), greedy, seed=55)
    assert g.winner is None and g.stalled and g.turn < 200
    for p in (0, 1):
        g.player = p
        assert list(g.plays()) == [Move("pass")]
        assert not list(g.claims())
    assert not play(greedy, greedy, limit=1).stalled


def test_exhausted_decks_and_fog():
    g = Game()
    g.decks = [[], []]
    g.hands[0] = ["Fog", "Scout", "R1"]
    place(g, 0, 0, "R2", "R3", "R4")
    place(g, 1, 0, "Y9", "G9", "O9")
    assert Move("Scout") not in g.legal()
    assert list(g.claims())
    g.step(Move("Fog", 0))
    assert not list(g.claims())
    g.step(Move("done"))
    assert g.player == 1 and list(g.claims()) == [Move("claim", 0)]


def test_agent_finds_winning_redeployment():
    g = Game()
    g.flags[:2] = [Flag(owner=0), Flag(owner=0)]
    place(g, 0, 2, "R8", "R9")
    place(g, 0, 3, "R10")
    g.hands[0] = ["Redeploy", "G5"]
    move = greedy(g.view(), g.legal())
    assert move == Move("Redeploy", 2, 3, "R10")
    g.step(move)
    g.step(greedy(g.view(), g.legal()))
    assert g.winner == 0

"""Replay actual mistakes, then vary the information available to a player."""

from collections import Counter
from random import Random

import pytest

from battle_line.agent import greedy
from battle_line.game import Flag, Game, Move
from battle_line.rules import TACTICS, TROOPS
from battle_line.search import learned, search
from battle_line.strategy import probabilistic, sample, tactical


@pytest.mark.parametrize("seed,turn", [(2, 27), (10, 19), (19, 51), (58, 45), (90, 26)])
def test_win_elsewhere(seed: int, turn: int):
    g = Game(seed)
    while g.turn < turn:
        g.step(greedy(g.view(), g.legal()))
    v = g.view()
    for policy in (tactical, probabilistic(), search(), learned((0.0,) * 7)):
        m = policy(v, g.legal())
        assert m != greedy(v, g.legal())
        if seed == 2:
            assert m.card == "O1"
        h = g.project(m)
        while h.winner is None and h.phase == "claim":
            h.step(h.legal()[0])
        assert h.winner == v.player
        assert g.view() == v


def scout() -> Game:
    g = Game(4)
    g.hands[0][0], g.decks[1][g.decks[1].index("Scout")] = "Scout", g.hands[0][0]
    g.decks[0].append(next(c for c in g.decks[1] if c in TROOPS))
    g.decks[1].remove(g.decks[0][-1])
    g.step(Move("Scout"))
    for draw in ("troop", "tactic", "troop"):
        g.step(Move(draw))
    return g


def test_scout_memory_and_privacy():
    g = scout()
    a, b = g.hands[0][:2]
    h = g.project(Move(b))
    h.step(Move(a))
    g.step(Move(a))
    g.step(Move(b))
    assert g.view().tops == ((b, a), ())
    for game in (g, h):
        game.step(Move("done"))
    assert g.view() == h.view()
    assert g.view().tops == ((), ())
    assert g.history[-1].move == Move("troop")
    g.step(g.legal()[0])
    g.step(Move("done"))
    g.step(Move("troop"))
    assert g.view().known == (b,)
    for seed in range(5):
        draw = sample(g.view(), Random(seed))
        assert draw.decks[0][-1] == a and b in draw.hands[1]
        assert draw.view() == g.view()
    g.step(g.legal()[0])
    g.step(Move("done"))
    g.step(Move("troop"))
    g.step(Move(b, 1))
    assert g.known[0] == set()


@pytest.mark.parametrize("tactics", [True, False])
def test_samples_respect_every_zone(tactics: bool):
    rng = Random(17)
    g = Game(23, tactics=tactics)
    while g.winner is None and g.turn < 60:
        v = g.view()
        other = sample(v, rng)
        assert other.view() == v
        assert other.legal() == g.legal()
        assert Counter(
            sum(other.hands + other.decks, [])
            + other.discards
            + [c for f in other.flags for c in f.cards()]
        ) == Counter(TROOPS + (TACTICS if tactics else ()))
        g.step(greedy(v, g.legal()))


def test_only_public_moves_and_deck_types_visible():
    g = Game(12)
    moves = g.legal()
    v = g.view()
    g.hands[1][0], g.decks[0][-1] = g.decks[0][-1], g.hands[1][0]
    assert search(99)(v, moves) == search(99)(g.view(), g.legal())
    assert probabilistic(99)(v, moves) == probabilistic(99)(g.view(), g.legal())


def test_break_imminent_advanced_claim():
    g = Game(advanced=True)
    g.flags[:2] = [Flag(owner=1), Flag(owner=1)]
    g.player = 1
    for c in ("R8", "R9", "R10"):
        g._put(2, c)
        g.turn += 1
    g.player = 0
    g.hands[0] = ["Mud", "B10"]
    g.step(Move("done"))
    assert tactical(g.view(), g.legal()) == Move("Mud", 2)


def test_scout_short_deck_and_moved_tie():
    g = Game()
    g.hands[0] = ["Scout", "Redeploy"]
    g.decks = [["P1"], ["Mud"]]
    assert Move("Scout") not in g.legal()
    for p in (0, 1):
        g.player = p
        for n in (1, 2, 3):
            g._put(int(n == 3 and p == 0), "RB"[p] + str(n))
            g.turn += 1
    g.player = 0
    g.step(Move("Redeploy", 0, 1, "R3"))
    assert not list(g.claims())
    g.player = 1
    assert list(g.claims()) == [Move("claim", 0)]


def test_committed_pair_statistics():
    import json
    from pathlib import Path
    from statistics import fmean

    from battle_line.benchmark import primary, score

    data = json.loads(
        (Path(__file__).parents[1] / "battle_line/results/benchmark.json").read_text()
    )
    assert data["primary"] == primary(data["tactical"]["pairs"])
    for key in ("reference", "tactical", "probabilistic", "search"):
        assert data[key]["score"] == fmean(map(score, data[key]["pairs"]))
    for model in data["learned"]["runs"]:
        assert model["score"] == fmean(map(score, model["pairs"]))
        assert len(model["weights"]) == 7


def test_mud_removal_tie_uses_retained_placements():
    g = Game()
    g.player = 1
    for c in ("Mud", "R1", "R2", "R3"):
        g._put(0, c)
        g.turn += 1
    g.player = 0
    for c in ("B1", "B2", "B3"):
        g._put(0, c)
        g.turn += 1
    g.player = 1
    g._put(0, "Y7")
    g.turn += 1
    g.player = 0
    g.hands[0] = ["Deserter"]
    g.step(Move("Deserter", -1, 0, "Mud"))
    assert "Y7" in g.discards and not list(g.claims())
    g.player = 1
    assert list(g.claims()) == [Move("claim", 0)]

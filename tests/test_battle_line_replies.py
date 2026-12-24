"""A counter is a possible response, not proof the other player holds it."""

from itertools import combinations
from random import Random

import pytest

from battle_line.counters import Pool, counters, last_slot, pool
from battle_line.game import Flag, Game, Move
from battle_line.plans import plans
from battle_line.rules import TACTICS, best
from battle_line.strategy import Forecast, sample


def pending():
    g = Game(advanced=True)
    g.flags[:2] = [Flag(owner=0), Flag(owner=0)]
    for c in ("R1", "R2", "R3"):
        g._put(2, c)
        g.turn += 1
    g.player = 1
    for c in ("B9", "G10"):
        g._put(2, c)
        g.turn += 1
    g.player = 0
    return g


def test_one_reply_matches_legal_placements():
    g = pending()
    v = g.view()
    report = counters(g, Forecast((2,), (), False, False), Pool(frozenset(), frozenset(TACTICS), 2))
    disruptive = set()
    for card in TACTICS:
        h = Game.public_position(v)
        h.hands[1] = [card]
        h.player = 1
        h.phase = "play"
        for action in h.legal():
            child = h.project(action)
            child.player = 0
            if not list(child.claims()):
                disruptive.add(card)
    assert disruptive == {"Mud", "Fog", "Deserter", "Traitor", "Redeploy"}
    assert report["stoppers"] == sorted(disruptive)
    hands = list(combinations(TACTICS, 2))
    assert report["stop"] == pytest.approx(
        sum(bool(disruptive.intersection(hand)) for hand in hands) / len(hands)
    )
    assert g.view() == v
    g.played[1] = 1
    assert (
        counters(g, Forecast((2,), (), False, False), Pool(frozenset({"Mud"}), frozenset(), 0))[
            "stop"
        ]
        == 0
    )


def test_two_independent_wins_cannot_both_be_removed():
    g = pending()
    g.flags[3:5] = [Flag(owner=0), Flag(owner=0)]
    for c in ("Y8", "Y9", "Y10"):
        g._put(5, c)
        g.turn += 1
    forecast = Forecast((2, 5), (), False, False)
    result = counters(g, forecast, Pool(frozenset({"Mud"}), frozenset(), 0))
    assert result["threat"] and result["stop"] == 0
    assert [risk["chance"] for risk in result["risks"]] == [1, 1]


def test_final_slot_distribution_against_enumeration():
    cards = ("R7", "R10", "B8", "G1", "P5")
    side = ("R8", "R9")
    dist = last_slot(side, 3, False, Pool(frozenset(), frozenset(cards), 2))
    maxima = [max(best((*side, c)) for c in hand) for hand in combinations(cards, 2)]
    assert dist[0][:2] == (4, 27)
    for r, s, chance in dist:
        assert chance == pytest.approx(sum(x >= (r, s) for x in maxima) / len(maxima))


def test_scout_and_hidden_cards():
    g = Game(advanced=True)
    g.step(Move("done"))
    g.tops[0][1] = [g.decks[1][-1]]
    g.known[0].add(g.hands[1][0])
    v = g.view()
    assert pool(v, True).chance(set(v.tops[1])) == 0
    assert pool(v, False).chance(set(v.known)) == 1
    expected = plans(v, g.legal(), replies=True)
    for seed in range(3):
        h = sample(v, Random(seed))
        assert plans(h.view(), h.legal(), replies=True) == expected


def test_redeploy_reopens_run():
    # Dropping the off-color 10 leaves B9 free to form a higher Wedge.
    g = pending()
    g.player = 1
    g.hands[1] = ["Redeploy"]
    g.phase = "play"
    move = Move("Redeploy", -1, 2, "G10")
    assert move in g.legal()
    assert list(g.claims()) == []
    g.player = 0
    assert list(g.claims()) == [Move("claim", 2)]
    g.player = 1
    g.step(move)
    g.step(Move("troop"))
    assert g.player == 0
    assert not list(g.claims())
    assert best(("B8", "B9", "B10")) > best(g.flags[2].sides[0])


def test_bl3_summary_recomputed_from_pairs():
    import json
    from collections import Counter
    from pathlib import Path
    from statistics import fmean

    from battle_line.benchmark import primary, score
    from battle_line.replies_benchmark import DESIGN

    data = json.loads((Path(__file__).parents[1] / "battle_line/results/replies.json").read_text())
    for r, spec in zip(data["series"], DESIGN, strict=True):
        pairs = r["pairs"]
        assert (r["opponent"], r["mode"], r["start"], len(pairs)) == spec
        assert all(len(pair) == 2 and set(pair) <= set("WLST") for pair in pairs)
        assert Counter("".join(pairs)) == Counter(r["counts"])
        assert fmean(map(score, pairs)) == r["score"]
    assert primary(data["series"][0]["pairs"]) == data["primary"]

"""The projection API must never consult the true hidden deal."""

from random import Random

from battle_line.game import Game, Move
from battle_line.plans import plans
from battle_line.strategy import sample


def test_private_ceiling_does_not_prove_a_public_claim():
    g = Game()
    for c in ("R7", "R8", "R9"):
        g._put(0, c)
    g.player = 1
    for c in ("B8", "B9"):
        g._put(0, c)
    g.player = 0
    g.hands[0] = ["B10", "O1"]
    moves = g.legal()
    data = plans(g.view(), moves)
    hold = data["options"][moves.index(Move("O1", 1))]
    show = data["options"][moves.index(Move("B10", 1))]
    assert data["table"][hold["line"][0]]["ceiling"] == (4, 24)
    assert hold["claims"] == () and show["claims"] == (0,)
    assert hold["spent"] == 2 and show["spent"] == 1


def test_plans_do_not_depend_on_opponent_deal():
    g = Game(9)
    g.step(g.legal()[0])
    g.step(Move("done"))
    g.step(Move("tactic"))
    g.step(g.legal()[0])
    g.step(Move("done"))
    g.step(Move("troop"))
    expected = plans(g.view(), g.legal())
    for seed in range(4):
        other = sample(g.view(), Random(seed))
        assert plans(other.view(), other.legal()) == expected


def test_afterstate_indexes_original_hand_and_budget():
    g = Game()
    g.hands[0] = ["Alexander", "Darius", "R5", "B6"]
    g._put(0, "R4")
    moves = g.legal()
    data = plans(g.view(), moves)
    after = data["options"][moves.index(Move("Alexander", 0))]
    assert after["spent"] == 1 and after["leader"] and after["allowance"] == 0
    slot = data["table"][after["line"][0]]
    assert (4, 4, 15, 0, 0) in slot["finishes"]
    # The shared table is unfiltered. Its Darius entry is excluded by the allocator.
    assert any(mask == 2 and leaders == 1 for mask, _, _, _, leaders in slot["finishes"])


def test_frozen_tournament_record():
    import json
    from collections import Counter
    from pathlib import Path
    from statistics import fmean

    from battle_line.benchmark import primary, score
    from battle_line.tournament import DESIGN

    data = json.loads((Path(__file__).parents[1] / "battle_line/results/planner.json").read_text())
    for spec, row in zip(DESIGN, data["series"], strict=True):
        pairs = row["pairs"]
        assert (row["opponent"], row["mode"], row["start"], len(pairs)) == spec
        counts = Counter("".join(pairs))
        assert all(len(pair) == 2 for pair in pairs)
        assert counts == Counter(row["counts"])
        assert row["score"] == fmean(map(score, pairs))
    assert primary(data["series"][0]["pairs"]) == data["primary"]

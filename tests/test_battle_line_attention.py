import json
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

from battle_line.attention import ARMS, base, deal, grouped, scan, summarize
from battle_line.effort import analyze
from battle_line.game import Game, Move
from battle_line.puzzles import double_claim, move, standstill
from battle_line.rules import VALUE, won
from battle_line.sweep import audit, first_win, sweep

ROOT = Path(__file__).resolve().parents[1] / "battle_line" / "results"


def test_logged_counts():
    d = json.loads((ROOT / "attention.json").read_text())
    s = json.loads((ROOT / "sweep.json").read_text())
    assert d["arms"] == list(ARMS)
    for name, n in (("greedy", 128), ("tactical", 32)):
        rows = d[name]["rows"]
        assert len(rows) == n
        assert rows[0] == deal((51000, name == "tactical"))
        assert summarize(rows) == d[name]["summary"]
        stats = s[name]["stats"]
        for k in ("turns", "remote_tests", "local_tests", "links", "first_tests"):
            assert stats[k] == sum(x[1].get(k, 0) for x in rows)
        assert stats["skipped"] <= stats["turns"]
        assert len(s[name]["examples"]) == sum(x[1].get("miss1", 0) for x in rows)
    assert audit(False, 1)["stats"]["turns"] == d["greedy"]["rows"][0][1]["turns"]


def test_full_engine_oracle():
    for g in (double_claim(), standstill(before_draw=True), Game(seed=71)):
        while g.winner is None and not g.stalled and g.turn <= 55:
            moves = g.legal()
            v = g.view()
            if v.phase == "play" and (troops := tuple(m for m in moves if m.card in VALUE)):
                expected = []
                for m in troops:
                    h = g.project(m)
                    for claim in tuple(h.claims()):
                        h.step(claim)
                        if h.winner is not None:
                            expected.append(m)
                            break
                wins, _ = scan(v, troops, Counter())
                assert wins[99] == expected
                assert first_win(v, troops, Counter()) == next(iter(expected), None)
                assert grouped(v, troops, Counter()) == base(v, moves)
                assert sweep(v, moves) == (expected[0] if expected else base(v, moves))
            g.step(base(v, moves))


def test_stall_depends_on_the_draw():
    g = standstill(before_draw=True)
    assert g.turn == 28 and g.legal() == (Move("troop"), Move("tactic"))
    move(g, Move("troop"))
    assert len(g.legal()) == 7
    for reply in g.legal():
        h = standstill(before_draw=True)
        move(h, Move("troop"))
        move(h, reply, "troop")
        for i in range(3):
            move(h, Move(h.hands[1][-1], 8))
            if i < 2:
                assert h.legal() == (Move("pass"),)
                assert not list(h.claims())
                move(h, Move("pass"))
        assert h.winner == 1 and won(tuple(f.owner for f in h.flags), 1)


def test_timing_contrasts():
    rows = [
        dict(
            n=n,
            show=s,
            hint=h,
            studyMs=100 * n + 50 * (not s),
            responseMs=800 + 60 * (not h),
            choice=2,
            answer=2 if s else 4,
            correct=s,
        )
        for n, s, h in product((1, 2, 4), (True, False), (True, False))
    ] * 2
    session = dict(record=rows, version=1, discarded=0)
    d = analyze([session])["contrasts"]
    assert d["four_minus_one"]["total_ms"] == {"mean": 300}
    assert d["covered_minus_visible"]["error_pp"] == {"mean": 100}
    assert d["infer_minus_given"]["reply_ms"] == {"mean": 60}
    with pytest.raises(ValueError):
        analyze([dict(session, record=rows[:-1])])

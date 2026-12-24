import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import pytest

from battle_line.benchmark import primary, score
from battle_line.compress import block, select, winners
from battle_line.game import Move
from battle_line.guide import guide
from battle_line.puzzles import double_claim, move, report, standstill
from battle_line.short import BOOK, decode, encode, short
from battle_line.sim import policy

RESULTS = Path(__file__).resolve().parents[1] / "battle_line" / "results"


def test_selection():
    data = json.loads((RESULTS / "compression.json").read_text())
    assert data["book"] == json.loads(json.dumps(BOOK))
    assert len(data["train"]) == 117
    assert (
        [r["program"] for r in winners(data["train"])]
        == [r["program"] for r in data["validation"]]
        == [r["program"] for r in data["test"]]
    )
    assert len(data["test"]) == 13
    for rows, start, n in [
        (data["train"], 38100, 12),
        (data["validation"], 38200, 32),
        (data["test"], 38300, 96),
        ([data["tactical"]], 38400, 32),
    ]:
        for r in rows:
            p = tuple(r["program"])
            assert decode(r["code"]) == p and encode(p) == r["code"] and len(r["code"]) == r["bits"]
            assert r["start"] == start and len(r["pairs"]) == n
            assert all(len(x) == 2 and set(x) <= set("WLST") for x in r["pairs"])
            assert fmean(map(score, r["pairs"])) == r["score"]
    for code in ("", "1", "00", "11100000"):
        with pytest.raises(ValueError):
            decode(code)
    assert select(data["validation"])["program"] == data["selected"] == ["formation", "contest"]
    assert select(data["validation"], 0.15)["program"] == ["formation"]
    assert "2. Prefer" in guide(5) and "2. Prefer" not in guide(15)
    rows = {tuple(r["program"]): r for r in data["test"]}
    selected = rows[tuple(data["selected"])]
    assert primary(selected["pairs"]) == data["primary"]
    assert selected["usage"]["ties"] == 2670 and selected["usage"]["plays"] == 3507
    assert data["tactical"]["program"] == data["selected"] and data["tactical"]["score"] == 18 / 64
    a, b, c = [
        "".join(rows[p]["pairs"])
        for p in (("formation",), ("formation", "contest"), ("formation", "contest", "high"))
    ]
    assert [x.count("W") for x in [a, b, c]] == [99, 108, 109]
    assert Counter(zip(b, c, strict=True)) == {
        ("W", "W"): 84,
        ("L", "L"): 59,
        ("L", "W"): 25,
        ("W", "L"): 24,
    }
    train = next(r for r in data["train"] if r["program"] == data["selected"])
    assert block((tuple(data["selected"]), 38100, 1, False))[1] == train["pairs"][:1]


def test_exhaustive_and_replays():
    r = report()
    assert json.loads(json.dumps(r)) == json.loads((RESULTS / "puzzles.json").read_text())
    assert r["new_claims"] == list(range(6))
    assert r["with_tactics"] == list(range(8))
    assert r["wedges"] == dict(live=[9642, 528408], impossible=[0, 24])
    assert sum(r["triples"]["layouts"]) == 13528
    assert r["triples"]["minimal_failures"] == [0, 1728, 64, 5, 0, 0]
    assert r["turns"] == 29 and r["stalled"]
    g = standstill()
    assert g.played == [0, 1] and [f.owner for f in g.flags] == [-1, 1] * 4 + [-1]
    assert r["flags"][:3] == [0] * 3 and r["winner"] == 0


def test_the_cost_of_playing_high():
    g = double_claim()
    assert g.turn == 19 and not list(g.claims())
    player = policy("short", 0, 0, ())
    assert player(g.view(), g.legal()) == Move("R3", 3)
    high = short(("formation", "contest", "high"))
    assert high(g.view(), g.legal()) == Move("R8", 3)
    for m in g.legal():
        h = double_claim()
        move(h, m)
        assert (h.winner == 0) == (m.card == "R3")

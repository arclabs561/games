from pokemon.tower_story import story


def test_silver_story_reconciles_to_recorded_attempts():
    d = story()
    assert d["orders"][0] == d["orders"][1][::-1] and d["runs"] == 4
    for (a, b), counts in zip((d["attempts"], d["repeat"]), ((51, 73), (54, 77)), strict=True):
        assert len(a) == len(b) == 128
        assert tuple(sum(x >= 35 for x in v) for v in (a, b)) == counts
    a, b = d["attempts"]
    assert sum(x < 35 <= y for x, y in zip(a, b, strict=True)) == 39
    assert sum(y < 35 <= x for x, y in zip(a, b, strict=True)) == 17
    assert [c["index"] for c in d["clips"]] == [26, 91]
    x, y = d["clips"][0]["battles"]
    assert x["events"][0]["move"] == "Ice Punch" and x["events"][1]["who"] == "Dragonite"
    assert y["events"][0]["move"] == "Disable" and y["events"][0]["miss"]
    for i, r in enumerate([x, y]):
        slot = int(r["commands"][0][0].split()[1]) - 1
        assert d["orders"][i][0]["moves"][slot] == "Dragon Claw"


def test_commands_and_scores_are_different_from_engine_damage():
    from pokemon.tower_story import read

    d = story()
    a, b = d["clips"][0]["battles"]
    op = a["opening"]
    assert round((42 * 80 * op["attack"] / op["defense"] / 50 + 2) * 1.5 * 0.925, 6) == round(
        op["risk"], 6
    )
    assert op["risk"] < op["hp"] and "|-damage|p1a: Dragonite|0 fnt" in a["log"]
    assert [r["score"] for r in a["trainer"]["rows"]] == [99, 99, 104, 100]
    assert [r["score"] for r in b["trainer"]["rows"]] == [99, 99, 100, 100]
    assert a["commands"][0] == ["move 1", "move 3"]
    assert b["commands"][0] == ["move 4", "move 4"]
    assert a["trainer"]["tieDraw"] == b["trainer"]["tieDraw"] >= 0.5
    s = read("scout-example")
    assert s["after"][s["favorite"]] - s["after"][s["original"]] < 0.05
    assert [sum(s["wins"][i::2]) for i in (0, 1)] == [8, 5]


def test_committed_replays_with_showdown():
    import os
    from pathlib import Path

    import pytest

    from pokemon.tower_story import replay

    sim = os.environ.get("SHOWDOWN_SIM")
    if not sim:
        pytest.skip("Set SHOWDOWN_SIM to a built pinned simulator")
    assert replay(Path(sim)) == {"verified": 4}

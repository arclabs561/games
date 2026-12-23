import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from pokemon.scale_policy_audit import summarize
from pokemon.scale_radar import Box, dataset, draw, normalized, speed_table
from tests.frontier_paths import EMERALD_ROOT


def test_radius_fraction_not_team_relative():
    assert normalized([0, 31, 0, 31, 0, 31], [31] * 6) == [0, 1, 0, 1, 0, 1]
    assert normalized([126] * 6, [252] * 6) == [0.5] * 6
    with pytest.raises(ValueError):
        normalized([32] * 6, [31] * 6)


def test_script_match_requires_order_and_preserves_caps():
    teams = [[[n], ["W"], ["X"], "power"] for n in range(64)]
    teams[0] = [["Wobbuffet"], ["W"], ["X"], "damage"]
    teams[1] = [*teams[0][:3], "tactical"]
    teams[2] = [["Wobbuffet"], ["X"], ["W"], "power"]
    rows = [[[1, False, "p1", "m1m1"]] * 15 for _ in teams]
    rows[1] = [[0, True, "", "m1m1"]] * 15
    c, p = summarize(
        dict(entrants=teams, champion=teams[1]), dict(teams=teams, results=rows), tuple
    )
    assert c["winner_other"] == 1 and c["winner_all"] == 0
    pair = p["damage vs tactical"]
    assert pair["contrasts"] == 1 and pair["games"] == 15
    assert pair["all_first_wins"] == pair["second_caps"] == 15
    assert pair["counter_opening_disagreement"] == 0


def test_pinned_roster_calculations(tmp_path, monkeypatch):
    root = EMERALD_ROOT
    if not root.exists():
        pytest.skip("Pinned Emerald source unavailable")
    box = Box(root, True)
    team = [["Shedinja", 4, "", ""], ["Latios", 1, "", ""], ["Metagross", 3, "", ""], "damage"]
    races = [
        dict(seed=1, generation=1, champion=team, arm=a, wins=13) for a in ("evolution", "control")
    ]
    monkeypatch.setattr("pokemon.scale_radar.read_step", lambda *_: dict(races=races))
    data = dataset(box, tmp_path, 1, tmp_path)
    s = next(p for p in data["species"] if p["name"] == "Shedinja")
    assert data["ceilings"] == [282, 201, 276, 180, 279, 207]
    assert s["builds"][4]["stats"] == [1, 133, 58, 33, 50, 53]
    assert s["builds"][4]["extra"][5] == 32
    assert s["builds"][0]["stats"] == [1, 133, 58, 33, 50, 85]
    chart = draw(data, 0)
    FigureCanvasAgg(chart).draw()
    assert any(t.get_text() == "Speed target missed" for t in chart.texts)
    table = speed_table(root)
    assert len({(r["template"], r["iv"]) for r in table}) == len(table) == 612
    assert sum(t["speed"] < 53 for t in table) == 40

import json
import os
from pathlib import Path

import pytest

from pokemon.frontier_examples import example, read
from pokemon.frontier_island import NAMES
from pokemon.p41 import finish, summarize
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


def test_streak_rules_and_recount():
    win = dict(winner="p1", capped=False)
    cap = dict(winner="p1", capped=True)
    assert finish([win, cap]) == 1
    assert finish([win] * 70) == 70
    with pytest.raises(ValueError):
        finish([cap, win])
    data = read("p41")
    assert summarize(data["rows"]) == data["summary"]
    data["rows"][0]["scores"] = [None] * 6
    with pytest.raises(ValueError, match="Practice"):
        summarize(data["rows"])


def test_island_receipt():
    data = read("island")
    assert tuple(data["facilities"]) == NAMES
    for name, row in data["facilities"].items():
        assert row["limits"] and row["games"]
        if name in ("arena", "palace", "tower"):
            assert all(g["winner"] == "p1" and not g["capped"] for g in row["games"][:-1])
    assert len(data["facilities"]["dome"]["games"]) == 15
    assert [b["winner"] for b in data["example"]] == ["p1", "p2"]
    for arm, move in zip(data["example"], ["Psychic", "Reflect"], strict=True):
        assert any(s.startswith("|move|p1a: Gardevoir|" + move + "|") for s in arm["log"])


@pytest.mark.skipif(not os.getenv("SHOWDOWN_SIM"), reason="Requires Frontier setup")
def test_all_seven_replay():
    deps = EMERALD_ROOT.resolve().parent
    if (deps / "showdown/dist/sim") != SHOWDOWN_ROOT.resolve():
        pytest.skip("Requires paired setup")
    assert json.loads(json.dumps(example(Path(deps)))) == read("island")


def test_plot_board_pairs_each_match_to_the_same_game():
    from pokemon.frontier_examples import gallery

    data = gallery()
    assert (data["inputs"], data["hidden"], data["weights"]) == (43, 32, 1408)
    assert len(data["search"]["rows"]) == 20
    assert len(data["later"]["rows"]) == 320
    assert sum(len(g["branches"]) for g in data["later"]["rows"]) == 12491
    assert data["split"]["audit"]["agreements"] == 354

import json
from pathlib import Path

import pytest

from pokemon.submission import emerald, submit
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


def recipe():
    return json.loads(Path("pokemon/submissions/emerald.json").read_text())


@pytest.mark.parametrize(
    ("species", "error"),
    [
        (["RAYQUAZA", "MANECTRIC", "GARDEVOIR"], "Banned"),
        (["RAYQUAZA"] * 3, "Banned"),
        (["MANECTRIC"] * 3, "Duplicate"),
    ],
)
def test_entry_clauses(species, error):
    rows = recipe()["team"]
    for row, key in zip(rows, species, strict=True):
        row["species"] = key
    with pytest.raises(ValueError, match=error):
        emerald(None, rows)


def test_unknown_game_and_stat_overrides_fail_closed():
    data = recipe()
    with pytest.raises(ValueError, match="Unsupported"):
        submit(dict(data, game="ruby"), None)
    for field in ("ivs", "nature", "ability", "level", "item"):
        with pytest.raises(ValueError, match="Expected exactly"):
            emerald(None, [dict(r, **{field: 1}) for r in data["team"]])


@pytest.mark.skipif(not EMERALD_ROOT.is_dir(), reason="Requires Emerald source")
def test_first_matches_and_teaching():
    data = recipe()
    result = emerald(EMERALD_ROOT, data["team"])
    assert [m["encounters"] for m in result["origins"]] == [3, 9, 6]
    assert [m["ivs"]["spe"] for m in result["team"]] == [6, 0, 1]
    assert result["rare_candies"] == 98
    assert result["teaching"][0]["route"]["level"] == 49
    assert result["teaching"][0]["route"]["stage"] == "BAGON"
    data["team"][1]["moves"][0] = "EARTHQUAKE"
    with pytest.raises(ValueError, match="joint teaching"):
        emerald(EMERALD_ROOT, data["team"])


@pytest.mark.skipif(
    not SHOWDOWN_ROOT.is_dir() or not EMERALD_ROOT.is_dir(), reason="Requires battle dependencies"
)
def test_scripted_submission():
    deps = EMERALD_ROOT.parent
    if (
        SHOWDOWN_ROOT.resolve() != (deps / "showdown/dist/sim").resolve()
        or EMERALD_ROOT.name != "pokeemerald"
    ):
        pytest.skip("Requires frontier-setup layout")
    result = submit(recipe(), deps)
    assert result["battle"]["winner"] == "p1"
    assert result["battle"]["commands"]

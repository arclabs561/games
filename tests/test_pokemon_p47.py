import copy
import json
from pathlib import Path

import pytest

from pokemon.p47 import summarize


def test_survivor_denominators_and_late_observations():
    rows: list[dict] = [dict(i=i, wins=[1] * 70, caps=0) for i in range(64)]
    rows[0]["wins"][0] = 0
    data = summarize(rows)
    first = data["rounds"][0]
    assert (first["reached"], first["survived"]) == (64, 63)
    assert (first["fixed_wins"], first["fixed_games"]) == (447, 448)
    assert (first["conditional_wins"], first["conditional_games"]) == (441, 442)
    later = data["rounds"][1]
    assert later["fixed_games"] == 448 and later["conditional_games"] == 441
    assert data["rounds"][4]["brain_games"] == 64
    assert data["rounds"][4]["ordinary_games"] == 384
    invalid = copy.deepcopy(rows)
    invalid[0]["wins"] = [1]
    with pytest.raises(ValueError):
        summarize(invalid)


def test_recorded_counts():
    data = json.loads(Path("pokemon/results/p47.json").read_bytes())
    assert summarize(data["rows"]) == data["summary"]
    assert data["summary"]["games"] == 4480

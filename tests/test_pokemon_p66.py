import json

import numpy as np
import pytest

from pokemon.overnight import HERE
from pokemon.p66 import describe, ranks, scores, summarize


def test_fresh_scores_do_not_select_teams():
    a = np.repeat(np.linspace(0, 1, 240)[:, None], 32, axis=1)
    b = describe(a, 1 - a)
    assert b["groups"][0] == list(range(80))
    assert b["gap"] < 0
    assert b["moved"][0] == [0, 0, 80]
    assert b["spearman"] == pytest.approx(-1)
    assert ranks(np.array([0.2, 0.5, 0.5, 1])).tolist() == [1, 2.5, 2.5, 4]


def test_flat_field_has_no_rank_signal():
    a = np.full((240, 32), 0.5)
    b = describe(a, a)
    assert b["spearman"] is None and b["gap"] == 0 and b["p"] == 1
    assert b["interval"] == [0, 0]
    assert scores("WLDCLLWW" * 8)[:4].tolist() == [0.5, 0.5, 0, 1]
    with pytest.raises(ValueError):
        scores("Z" * 64)


def test_frozen_thirds_and_held_out_matchups():
    data = json.loads((HERE / "results/p66.json").read_bytes())
    assert summarize(data["rows"]) == data["summary"]
    teams = [r["team"] for r in data["rows"]] + data["panels"]["rank"] + data["panels"]["test"]
    assert len({tuple(m["species"] for m in team) for team in teams}) == 304
    assert sum(data["summary"]["counts"].values()) == 92160

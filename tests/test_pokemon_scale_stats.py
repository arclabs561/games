from copy import deepcopy

import numpy as np
import pytest

from pokemon.scale_stats import CONDITIONS, paired_interval, summarize


def fixture():
    opponents = [
        ((f"A{i}", 0, "", ""), ("B", 0, "", ""), ("C", 0, "", ""), "damage") for i in range(64)
    ]
    # Different order and player belong to the same species cluster.
    opponents[1] = (opponents[0][1], opponents[0][0], opponents[0][2], "power")
    panel = [0, 1, 0, 1, 0, 1, 2]
    rows = [
        dict(seed=s, condition=c, panel=panel[:], wins=[[1, 1, 1, 1, 1, 1, 0], [0] * 7])
        for s in (1, 2)
        for c in CONDITIONS
    ]
    return rows, opponents


def test_weights_and_complete_crossed_evaluation():
    rows, opponents = fixture()
    result = summarize(rows, opponents)
    assert result["distinct_opponent_builds"] == 3
    assert result["distinct_opponent_trios"] == 2
    assert result["primary"]["difference"] == pytest.approx(6 / 7)
    assert result["primary"]["interval"] == [0.0, 1.0]
    assert result["conditions"]["selected"]["wins"] == [12, 0]
    assert result["total_evaluation_games"] == 196
    assert result["iv_sensitivity"]["paired_change_from_original"] == [0.0, 0.0]
    rows[-1]["wins"][0] = [0] * 7
    changed = summarize(rows, opponents)
    assert changed["primary"] == result["primary"]
    assert changed["iv_sensitivity"]["paired_change_from_original"][0] < 0


def test_bootstrap_matches_direct_replicated_game_enumeration():
    wins = np.array([[[1, 1, 1, 0], [0, 0, 0, 1]], [[0, 1, 1, 1], [1, 0, 0, 0]]])
    groups = [0, 0, 0, 1]
    rng = np.random.default_rng(4)
    samples = []
    for _ in range(1000):
        seeds = rng.integers(0, 2, 2)
        clusters = rng.integers(0, 2, 2)
        expanded = [i for group in clusters for i, g in enumerate(groups) if g == group]
        samples.append(np.mean([wins[s, 0, i] - wins[s, 1, i] for s in seeds for i in expanded]))
    assert paired_interval(wins, groups, 1000, 4) == np.percentile(samples, [2.5, 97.5]).tolist()


@pytest.mark.parametrize("kind", ["missing", "duplicate", "panel", "binary"])
def test_rejects_incomplete_or_misaligned_data(kind):
    rows, opponents = fixture()
    rows = deepcopy(rows)
    if kind == "missing":
        rows.pop()
    if kind == "duplicate":
        rows.append(rows[0])
    if kind == "panel":
        rows[-1]["panel"][0] = 3
    if kind == "binary":
        rows[-1]["wins"][0][0] = 2
    with pytest.raises(ValueError):
        summarize(rows, opponents)

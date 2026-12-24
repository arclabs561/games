"""Exact controls for shared-list uncertainty and tournament identity."""

import numpy as np
import pytest

from pokemon.p78_analysis import summarize, wilson


def test_wilson_extremes_preserve_nonzero_uncertainty():
    low, high = wilson(0, 200), wilson(200, 200)
    assert low["interval"][0] == 0
    assert 0.01 < low["interval"][1] < 0.03
    assert 0.97 < high["interval"][0] < 0.99
    assert high["interval"][1] == 1


def test_constant_paired_effect_and_stable_rank_order():
    finalists = [
        dict(seed=s, arm=a, mean=2 if a == "mate" else 0)
        for s in range(28)
        for a in ("mate", "clone")
    ]
    values = np.tile([2, 0] * 28, (200, 1))
    result = summarize(values, finalists)
    assert result["primary"]["mean"] == 2
    assert result["primary"]["interval"] == [2, 2]
    assert result["crossed_interval"] == [2, 2]
    assert result["primary"]["advance"]
    assert result["paired"]["attempts"] == dict(wins=5600, ties=0, losses=0)
    assert result["central14"] == 2
    assert result["old_leader"] == dict(index=0, rank=1, retained=True)
    assert result["teams"][0]["rank_interval"] == [1, 1]
    assert result["teams"][1]["rank"] == 29
    finalists[0]["seed"] = 1
    with pytest.raises(ValueError, match="identities"):
        summarize(values, finalists)


def test_archived_scores_reproduce_all_statistics_and_pair_by_seed():
    from pokemon.overnight import HERE
    from pokemon.p53_report import read

    old = read(HERE / "results/p76.json")["finalists"]
    study = read(HERE / "results/p78.json")
    scores = np.array([r["scores"] for r in study["rows"]])
    assert summarize(scores, old) == study["summary"]
    assert np.minimum(scores + 1, 70).sum() == study["totals"]["games"]
    # Archive positions follow the previous ranking. Changing the storage
    # order cannot change the paired estimate or number of winning runs.
    reversed_summary = summarize(scores[:, ::-1], old[::-1])
    assert reversed_summary["primary"] == study["summary"]["primary"]
    assert reversed_summary["paired"] == study["summary"]["paired"]

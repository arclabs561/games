import json
from pathlib import Path

import numpy as np
import pytest

from pokemon.p82 import summarize
from pokemon.p83 import aggregate, archived_blocks, report
from pokemon.p84 import analyze
from pokemon.p85 import analyze as screening

RESULTS = Path(__file__).parents[1] / "pokemon/results"


def stored(key):
    return json.loads((RESULTS / f"{key}.json").read_bytes())


def test_timing_and_acceptance_depend_on_paired_rows_and_peak_memory():
    result = stored("p82")
    records = result["records"]
    measured = result["summary"]
    assert [r["first"] for r in records] == ["default", "larger"] * 4
    assert summarize(records, measured["peak_mib"]) == measured
    assert not summarize(records, {"default": 20, "larger": 121})["adopt"]
    assert not summarize([dict(r, larger=r["default"]) for r in records], measured["peak_mib"])[
        "adopt"
    ]


def test_regenerate_fixed_order_and_lead_results_without_local_runs():
    sample = list(archived_blocks())
    trios = np.vstack([ids for ids, _ in sample])
    assert len(np.unique(np.sort(trios, axis=1), axis=0)) == len(trios)
    early = stored("p83")
    assert report([aggregate(y) for _, y in sample], early["revision"]) == early
    policy = stored("p84")
    assert dict(revision=policy["revision"], seed=84, **analyze(sample)) == policy
    # Independent direct score checks using all reserve orders with equal weight.
    actual = np.vstack([y for _, y in sample[40:]]).reshape(-1, 3, 2)
    assert actual.mean() == pytest.approx(policy["baseline_mean"])
    assert actual.mean(axis=2).max(axis=1).mean() == pytest.approx(policy["hindsight_mean"])
    assert policy["selected_mean"] <= policy["hindsight_mean"]


def test_prediction_report_changes_if_training_directions_reverse():
    sample = list(archived_blocks())
    result = analyze([(ids, 70 - y if i < 40 else y) for i, (ids, y) in enumerate(sample)])
    policy = stored("p84")
    assert result["baseline_mean"] == policy["baseline_mean"]
    assert result["hindsight_mean"] == policy["hindsight_mean"]
    assert result["selected_mean"] != policy["selected_mean"]


def test_screen_budget_results_recompute_from_every_recorded_order():
    data = stored("p85")
    assert dict(revision=data["revision"], **screening(v for _, v in archived_blocks())) == data
    assert data["trios"] == stored("p83")["summary"]["trios"]

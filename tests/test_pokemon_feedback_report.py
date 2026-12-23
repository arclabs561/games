import copy

import pytest

from pokemon.p53_report import scores, summary


def rows():
    return [
        dict(i=i, outcomes=[["WL"] * 64, ["WW"] * 64, ["DD"] * 64, ["LL"] * 64]) for i in range(64)
    ]


@pytest.mark.parametrize("pair,expected", [("WW", 256), ("WL", 128), ("DD", 128), ("LL", 0)])
def test_scores_count_each_side(pair, expected):
    assert scores([pair] * 64) == expected


@pytest.mark.parametrize(
    "bad",
    [
        ["WL"] * 63,
        ["WL"] * 65,
        ["W"] * 64,
        ["WWW"] * 64,
        ["WX"] * 64,
        ["wl"] * 64,
        [["W", "L"]] * 64,
        "WL" * 64,
        [None] * 64,
        None,
    ],
)
def test_scores_reject_malformed_saved_outcomes(bad):
    with pytest.raises(ValueError):
        scores(bad)


@pytest.mark.parametrize("study", [0, 52, 55, "54", None])
def test_summary_rejects_unknown_study(study):
    with pytest.raises(ValueError):
        summary(rows(), study)


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "missing_id", "missing_arm", "extra_arm"]
)
def test_summary_rejects_incomplete_or_ambiguous_pairs(fault):
    data = copy.deepcopy(rows())
    if fault == "missing":
        data.pop()
    elif fault == "duplicate":
        data[-1]["i"] = 0
    elif fault == "missing_id":
        del data[-1]["i"]
    elif fault == "missing_arm":
        data[-1]["outcomes"].pop()
    else:
        data[-1]["outcomes"].append(["WL"] * 64)
    with pytest.raises(ValueError):
        summary(data)


def test_primary_comparison_changes_with_preregistered_study():
    data = rows()
    old, rotating = summary(data, 53), summary(data, 54)
    assert [m["mean"] for m in rotating["methods"]] == [0.5, 1, 0.5, 0]
    assert rotating["changes"][1]["mean"] == 0.5
    assert old["changes"][3]["mean"] == -0.5
    assert rotating["advance"]
    assert not old["advance"]
    assert rotating["p"] < 0.05
    assert old["p"] < 0.05
    assert rotating["interaction"]["mean"] == -1

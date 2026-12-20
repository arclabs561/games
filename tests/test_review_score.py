"""Check identity gates and scoring against known blinded predictions."""

from copy import deepcopy

import pytest

from tools.review_score import DEFECTS, score


def trial():
    cases = [
        {
            "id": str(i),
            "pdf": f"pages/{i}.pdf",
            "sha256": str(i),
            "defect": defect,
            "region": None if defect == "control" else [0.2, 0.3, 0.6, 0.7],
        }
        for i, defect in enumerate(["control", *sorted(DEFECTS)])
    ]
    documents = [{"pdf": c["pdf"], "pdf_sha256": c["sha256"], "selected_pages": [1]} for c in cases]
    batches = [{"pdf": c["pdf"], "pages": [1], "complete": True, "issues": []} for c in cases]
    return {"cases": cases}, {"complete": True, "documents": documents, "batches": batches}


def issue(prediction, **changes):
    return {
        "prediction": prediction,
        "x": 40,
        "y": 50,
        "verdict": "supported",
        "kind": "fix",
        "problem": "A visible discrepancy",
        **changes,
    }


def test_detection_localization_and_control_are_separate():
    manifest, report = trial()
    for c, b in zip(manifest["cases"][1:], report["batches"][1:], strict=True):
        b["issues"] = [issue(c["defect"]), issue(c["defect"])]
    report["batches"][1]["issues"] = [issue(manifest["cases"][1]["defect"], x=90)]
    report["batches"][0]["issues"] = [
        issue("tiny"),
        issue("other"),
        issue("caption", verdict="uncertain"),
    ]
    report["batches"][2]["issues"].append(issue("spoiler"))
    result = score(manifest, report)
    assert result["detected"] == 6
    assert result["localized"] == 5
    assert result["localization_denominator"] == 6
    assert result["false_targeted_alarms"] == 1
    assert result["mismatched_alerts"] == 1
    assert result["unrelated_alerts"] == 1
    assert result["work"] == {}
    assert result["work_per_detected_case"] == {}


def test_no_hits_does_not_divide_by_zero_or_invent_cost():
    manifest, report = trial()
    report["work"] = {"calls": 7, "cache_read_tokens": 400}
    report["batches"][1]["issues"] = [
        issue("caption", verdict="refuted"),
        issue("caption", kind="explore"),
    ]
    result = score(manifest, report)
    assert result["detected"] == 0
    assert result["work_per_detected_case"] is None
    assert result["work"] == report["work"]


@pytest.mark.parametrize(
    "failure", ["incomplete", "batch_incomplete", "hash", "duplicate", "missing", "page", "point"]
)
def test_invalid_trial_is_rejected(failure):
    manifest, original = trial()
    report = deepcopy(original)
    if failure == "incomplete":
        report["complete"] = False
    elif failure == "batch_incomplete":
        report["batches"][0]["complete"] = False
    elif failure == "hash":
        report["documents"][0]["pdf_sha256"] = "wrong"
    elif failure == "duplicate":
        report["batches"][0] = report["batches"][1]
    elif failure == "missing":
        report["batches"].pop()
    elif failure == "page":
        report["documents"][0]["selected_pages"] = [2]
    else:
        report["batches"][0]["issues"] = [issue("tiny", x=101)]
    with pytest.raises(ValueError):
        score(manifest, report)

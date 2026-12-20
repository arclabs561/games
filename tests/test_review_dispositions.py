from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from tools import review_dispositions as rd


def example():
    batch = {
        "pdf": "/papers/game.pdf",
        "pages": [1],
        "issues": [
            {
                "page": 1,
                "kind": "fix",
                "problem": "Label overlaps",
                "location": "Figure 1",
                "action": "Move label",
                "evidence": "Text touches axis",
                "reason": "Visible overlap",
                "verdict": "confirmed",
            }
        ],
    }
    doc = {
        "viewer": {"mode": "desktop"},
        "images": {"1": {"sha256": "image"}},
        "text": {1: {"sha256": "text"}},
    }
    return batch, doc


def test_rejection_preserves_raw_finding_and_reason(tmp_path):
    batch, doc = example()
    original = deepcopy(batch["issues"][0])
    path = tmp_path / "ledger.json"
    rd.annotate_batch(batch, doc, "read", None, path)
    rd.reject({"batches": [batch]}, batch["issues"][0]["id"], "Intentional label", path)
    rd.annotate_batch(batch, doc, "read", None, path)
    issue = batch["issues"][0]
    assert issue["disposition"] == "rejected"
    assert issue["disposition_reason"] == "Intentional label"
    assert all(issue[k] == v for k, v in original.items())
    assert rd.load_ledger(path)["rejections"][0]["issue"]["evidence"] == original["evidence"]


@pytest.mark.parametrize("change", ["image", "text", "goal", "reference", "evidence", "missing"])
def test_changed_context_reopens(tmp_path, change):
    batch, doc = example()
    path = tmp_path / "ledger.json"
    rd.annotate_batch(batch, doc, "read", None, path)
    rd.reject({"batches": [batch]}, batch["issues"][0]["id"], "Intentional", path)
    if change == "image":
        doc["images"]["1"]["sha256"] = "new"
    elif change == "text":
        doc["text"][1]["sha256"] = "new"
    elif change == "evidence":
        batch["issues"][0]["evidence"] = "Different overlap"
    elif change == "missing":
        doc["images"] = {}
    rd.annotate_batch(
        batch,
        doc,
        "new" if change == "goal" else "read",
        {"sha256": "new"} if change == "reference" else None,
        path,
    )
    assert batch["issues"][0]["disposition"] == "reopened"


@pytest.mark.parametrize("field", ["pdf", "viewer", "problem", "action", "kind", "location"])
def test_different_issue_not_rejected(tmp_path, field):
    batch, doc = example()
    path = tmp_path / "ledger.json"
    rd.annotate_batch(batch, doc, "read", None, path)
    rd.reject({"batches": [batch]}, batch["issues"][0]["id"], "Intentional", path)
    if field == "pdf":
        batch["pdf"] = "/papers/other.pdf"
    elif field == "viewer":
        doc["viewer"]["mode"] = "phone"
    else:
        batch["issues"][0][field] = "different"
    rd.annotate_batch(batch, doc, "read", None, path)
    assert batch["issues"][0]["disposition"] == "new"


def test_concurrent_reasons_and_invalid_id(tmp_path):
    batch, doc = example()
    path = tmp_path / "ledger.json"
    rd.annotate_batch(batch, doc, "read", None, path)
    report = {"batches": [batch]}
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(lambda n: rd.reject(report, batch["issues"][0]["id"], str(n), path), range(8))
        )
    assert len(rd.load_ledger(path)["rejections"]) == 8
    with pytest.raises(ValueError, match="exactly one"):
        rd.reject(report, "missing", "reason", path)

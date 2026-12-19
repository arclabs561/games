"""Automatic review history stays bounded across visual eras, entirely offline."""

import json

import pytest

from tests.test_review_pass import vote
from tests.test_review_pass import workflow as workflow
from tools import review_history


@pytest.fixture
def series(workflow, monkeypatch, tmp_path):
    report, _, _, votes, comparisons = workflow
    out = tmp_path / "series"
    classifications = []
    calls = []

    def classify(previous, candidate, old_goals, new_goals, output):
        calls.append((previous, candidate, old_goals, new_goals))
        assert classifications, "Unexpected classifier invocation"
        return {
            "era": classifications.pop(0),
            "evidence": "Visible content changed.",
            "preserve": "Keep prior conclusions.",
        }

    monkeypatch.setattr(review_history, "classify", classify)

    def invoke(source, *options):
        return review_history.main([str(source), "--out", str(out), *options])

    def history():
        return json.loads((out / "history.json").read_text())

    first = report(150)
    assert invoke(first, "--goal", "read the diagram") == 0
    assert history()["era"] == 1
    assert history()["events"][-1]["decision"] == "START"
    return report, invoke, history, out, classifications, calls, votes, comparisons


def test_unchanged_rerun_is_idempotent_without_model_calls(series):
    report, invoke, history, _, _, calls, _, comparisons = series
    before = history()
    assert invoke(report(150)) == 0
    assert history() == before
    assert not calls and not comparisons


def test_same_era_uses_normal_reversed_pair_votes(series):
    report, invoke, history, out, classifications, calls, votes, comparisons = series
    classifications.extend(["same", "same"])
    votes.extend([vote("b", False), vote("a", False)])
    assert invoke(report(250)) == 0
    assert history()["era"] == 1
    assert history()["events"][-1]["decision"] == "PROMOTE"
    assert len(comparisons) == 2
    assert calls
    assert (out / "era-001/state.json").is_file()


def test_new_content_and_goal_require_mirrored_new_votes(series):
    report, invoke, history, out, classifications, calls, _, comparisons = series
    classifications.extend(["new", "new"])
    assert invoke(report(250), "--goal", "compare rectangle areas") == 0
    assert history()["era"] == 2
    assert history()["events"][-1]["decision"] == "NEW_ERA"
    assert (out / "era-001/state.json").is_file()
    assert (out / "era-002/state.json").is_file()
    assert len(calls) == 2 and not comparisons
    assert calls[0][0] == calls[1][1] and calls[0][1] == calls[1][0]


@pytest.mark.parametrize("answers", [("new", "same"), ("uncertain", "uncertain")])
def test_classifier_disagreement_or_uncertainty_stops(series, answers):
    report, invoke, history, out, classifications, _, _, comparisons = series
    before = json.loads((out / "era-001/state.json").read_text())["best"]
    classifications.extend(answers)
    assert invoke(report(250), "--goal", "compare rectangle areas") == 0
    assert history()["era"] == 1 and history()["closed"]
    assert history()["events"][-1]["decision"] == "STOP"
    assert json.loads((out / "era-001/state.json").read_text())["best"] == before
    assert not comparisons


def test_classifier_cannot_create_new_era_without_goal_or_scope_change(series):
    report, invoke, history, _, classifications, _, _, comparisons = series
    classifications.extend(["new", "new"])
    assert invoke(report(250)) == 0
    assert history()["era"] == 1 and history()["closed"]
    assert history()["events"][-1]["decision"] == "STOP"
    assert not comparisons


def test_goal_edit_alone_cannot_reset_unchanged_images(series):
    report, invoke, history, _, _, calls, _, comparisons = series
    assert invoke(report(150), "--goal", "compare rectangle areas") == 0
    assert history()["era"] == 1
    assert not calls and not comparisons


def test_exact_visual_cycle_stops_before_new_classifier_call(series):
    report, invoke, history, _, classifications, calls, votes, comparisons = series
    classifications.extend(["same", "same"])
    votes.extend([vote("b", False), vote("a", False)])
    invoke(report(250))
    call_count = len(calls)
    invoke(report(150))
    assert history()["closed"] and history()["events"][-1]["decision"] == "STOP"
    assert len(calls) == call_count and len(comparisons) == 2


def test_terminal_same_goal_cannot_reset(series):
    report, invoke, history, _, classifications, calls, _, comparisons = series
    classifications.extend(["uncertain", "uncertain"])
    invoke(report(250))
    call_count = len(calls)
    invoke(report(350))
    assert history()["closed"] and history()["era"] == 1
    assert len(calls) == call_count and not comparisons


def test_identity_drift_refuses_before_models(series):
    report, invoke, history, _, _, calls, _, comparisons = series
    candidate = report(250)
    data = json.loads(candidate.read_text())
    data["identity"]["model"] = "different-model"
    candidate.write_text(json.dumps(data))
    before = history()
    with pytest.raises(ValueError):
        invoke(candidate)
    assert history() == before and not calls and not comparisons


def test_changed_page_selection_can_start_new_era(series):
    report, invoke, history, out, classifications, calls, _, comparisons = series
    candidate = report(250)
    data = json.loads(candidate.read_text())
    document = data["documents"][0]
    document["selected_pages"] = [2]
    document["images"] = {"2": document["images"]["2"]}
    data["reviews"] = [row for row in data["reviews"] if row["pages"] == [2]]
    candidate.write_text(json.dumps(data))
    classifications.extend(["new", "new"])
    assert invoke(candidate) == 0
    assert history()["era"] == 2
    assert history()["events"][-1]["decision"] == "NEW_ERA"
    assert (out / "era-002/state.json").is_file()
    assert len(calls) == 2 and not comparisons


def test_classifier_bounds_images_and_caches_exact_inputs(workflow, monkeypatch, tmp_path):
    report, _, _, _, _ = workflow
    previous = review_history.review.load_report(report(150))
    candidate = review_history.review.load_report(report(250))
    calls = []

    def codex(prompt, images, schema, model, stats):
        calls.append((prompt, images, model))
        assert schema == review_history.SCHEMA
        assert 2 <= len(images) <= 4
        return {
            "era": "same",
            "evidence": "Only rectangle width changed.",
            "preserve": "Keep the page boundaries.",
        }

    monkeypatch.setattr(review_history.pages, "request_json", codex)
    out = tmp_path / "classifier"
    out.mkdir()
    goals = ["read the diagram"]
    first = review_history.classify(previous, candidate, goals, goals, out)
    assert review_history.classify(previous, candidate, goals, goals, out) == first
    assert len(calls) == 1
    review_history.classify(candidate, previous, goals, goals, out)
    assert len(calls) == 2
    assert calls[0][1] == calls[1][1][::-1]
    review_history.classify(previous, candidate, goals, ["compare areas"], out)
    assert len(calls) == 3
    assert len(list((out / "reflections").glob("*.json"))) == 3


def test_same_task_repagination_preserves_active_pass(series):
    report, invoke, history, _, classifications, _, votes, comparisons = series
    before = history()
    path = report(250)
    snapshot = json.loads(path.read_text())
    snapshot["documents"][0]["selected_pages"] = [2]
    snapshot["reviews"] = [r for r in snapshot["reviews"] if r["pages"] == [2]]
    path.write_text(json.dumps(snapshot))
    classifications.extend(["same", "same"])
    with pytest.raises(ValueError, match="pagination"):
        invoke(path)
    assert history()["events"][-1]["decision"] == "PAUSE"
    assert history()["events"][-1]["best"] == before["events"][0]["best"]
    assert not history()["closed"] and not comparisons
    votes.extend([vote("b"), vote("a")])
    invoke(report(250))
    assert history()["events"][-1]["decision"] == "PROMOTE"


def test_repair_interrupted_history_without_another_vote(series, monkeypatch):
    report, invoke, history, out, classifications, calls, votes, comparisons = series
    path = report(250)
    classifications.append("same")
    votes.extend([vote("b"), vote("a")])
    with monkeypatch.context() as patch:

        def fail(*args):
            raise OSError("interrupted after durable state")

        patch.setattr(review_history.review, "render_decision", fail)
        with pytest.raises(OSError, match="interrupted"):
            invoke(path)
    assert history()["events"][-1]["decision"] == "START"
    invoke(path)
    assert [e["decision"] for e in history()["events"]] == ["START", "PROMOTE"]
    assert (out / "era-001" / "decision-02.json").exists()
    assert len(calls) == 1 and len(comparisons) == 2


def test_global_limit_includes_new_baselines(series):
    report, invoke, history, _, classifications, calls, _, _ = series
    classifications.extend(["new"] * 20)
    for i in range(1, 10):
        invoke(report(150 + 5 * i), "--goal", f"New purpose {i}")
    assert history()["closed"]
    assert len(history()["events"]) == 1 + review_history.MAX_CHANGES
    assert len(calls) == 2 * (review_history.MAX_CHANGES - 1)


def test_repagination_cannot_buy_unbounded_assessments(series):
    report, invoke, history, _, classifications, calls, _, comparisons = series
    classifications.extend(["same"] * 12)
    for n in range(review_history.MAX_CHANGES - 1):
        candidate = report(230 + n)
        report_data = json.loads(candidate.read_text())
        report_data["documents"][0]["selected_pages"] = [2]
        report_data["reviews"] = [r for r in report_data["reviews"] if r["pages"] == [2]]
        candidate.write_text(json.dumps(report_data))
        for _ in range(2):
            with pytest.raises(ValueError, match="pagination"):
                invoke(candidate)
        assert len(calls) == n + 1
    invoke(report(350), "--goal", "Relabel the axes")
    invoke(report(360), "--goal", "Switch to a workbook")
    assert len(calls) == review_history.MAX_CHANGES - 1
    assert history()["closed"] and not comparisons


def test_unavailable_provider_records_incomplete_usage_for_pair(tmp_path, monkeypatch):
    def fail(prompt, images, schema, model, stats):
        stats["unreported"] = 1
        raise RuntimeError("offline")

    monkeypatch.setattr(review_history.pages, "request_json", fail)
    cache = tmp_path / "vote.json"
    with pytest.raises(RuntimeError, match="offline"):
        review_history.pages.judgment(
            "test", [], review_history.review.VOTE_SCHEMA, "offline", cache, stage="pairs"
        )
    assert not cache.exists()
    assert json.loads(cache.with_suffix(".usage.json").read_text()) == {"unreported": 1}

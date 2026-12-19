"""Frozen review passes use real reports and offline, order-controlled votes."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_review_pages import write_two_page_pdf
from tools import review_pages, review_pass


@pytest.fixture
def workflow(monkeypatch, tmp_path):
    if not all(shutil.which(tool) for tool in ("pdfinfo", "pdftoppm")):
        pytest.skip("Poppler is required for real review reports")
    actual_run = subprocess.run
    votes = []
    comparisons = []

    def offline(command, **kwargs):
        if command[0] != "codex":
            assert command[0] in ("pdfinfo", "pdftoppm")
            return actual_run(command, **kwargs)
        if command[1:] == ["--version"]:
            return subprocess.CompletedProcess(command, 0, "offline-agent", "")
        output = Path(command[command.index("--output-last-message") + 1])
        schema = json.loads(Path(command[command.index("--output-schema") + 1]).read_text())
        if "verdict" in schema["properties"]:
            comparisons.append(command)
            assert votes, "Unexpected comparison; never call a live model"
            vote = votes.pop(0)
            if isinstance(vote, Exception):
                raise vote
            output.write_text(json.dumps(vote))
        else:
            match = re.search(r"pages (\[[\d, ]+\])", kwargs["input"])
            assert match is not None
            pages = json.loads(match[1])
            output.write_text(
                json.dumps(
                    {
                        "pages": [
                            {"page": page, "assessment": "Inspected", "findings": []}
                            for page in pages
                        ]
                    }
                )
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", offline)
    pdf = tmp_path / "study.pdf"
    reports = []

    def report(width, rotation=0):
        write_two_page_pdf(pdf, width, rotation)
        out = tmp_path / f"review-{len(reports)}"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "review_pages.py",
                str(pdf),
                "--out",
                str(out),
                "--batch-size",
                "1",
                "--model",
                "offline-model",
            ],
        )
        assert review_pages.main() == 0
        reports.append(out / "report.json")
        return reports[-1]

    out = tmp_path / "pass"

    def invoke(action, source, *args):
        monkeypatch.setattr(
            sys, "argv", ["review_pass.py", action, str(source), "--out", str(out), *args]
        )
        return review_pass.main()

    return report, invoke, out, votes, comparisons


def vote(verdict, goals_met=True):
    return {
        "verdict": verdict,
        "goals_met": goals_met,
        "evidence": "The changed rectangle remains within the page.",
    }


def read(out, name="state"):
    return json.loads((out / f"{name}.json").read_text())


def start(workflow):
    report, invoke, out, votes, comparisons = workflow
    baseline = report(150)
    assert invoke("start", baseline, "--goal", "Keep rectangles inside the page") == 0
    assert read(out, "decision")["decision"] == "START"
    return baseline, read(out)["best"]


def test_freezes_baseline_goals_and_rejects_goal_changes(workflow):
    baseline, best = start(workflow)
    _, invoke, out, _, comparisons = workflow
    manifest = read(out, "manifest")
    assert manifest["goals"] == ["Keep rectangles inside the page"]
    assert set(manifest["rubric"]) == {"math", "typography", "typst"}
    assert all(
        Path(item["image"]["path"]).is_relative_to(out)
        for item in manifest["baseline"]["pages"].values()
    )
    with pytest.raises(ValueError, match="immutable"):
        invoke("start", baseline, "--goal", "Different goal")
    manifest["goals"] = ["Tampered goal"]
    (out / "manifest.json").write_text(json.dumps(manifest))
    assert invoke("compare", baseline) == 0
    assert read(out)["best"] == best and read(out)["terminal"]
    assert not comparisons


def test_reversed_order_unanimity_accepts_all_changed_pages(workflow):
    start(workflow)
    report, invoke, out, votes, comparisons = workflow
    candidate = report(250, rotation=90)
    votes.extend([vote("b"), vote("a")] * 2)
    assert invoke("compare", candidate) == 0
    assert read(out, "decision")["decision"] == "ACCEPT"
    assert len(comparisons) == 4 and not votes
    for forward, reverse in zip(comparisons[::2], comparisons[1::2], strict=True):
        first = [forward[i + 1] for i, arg in enumerate(forward) if arg == "--image"]
        second = [reverse[i + 1] for i, arg in enumerate(reverse) if arg == "--image"]
        assert first == second[::-1]


@pytest.mark.parametrize("pair", [("b", "b"), ("tie", "tie"), ("regression", "regression")])
def test_uncertain_comparison_retains_incumbent(workflow, pair):
    _, best = start(workflow)
    report, invoke, out, votes, _ = workflow
    votes.extend(map(vote, pair))
    assert invoke("compare", report(250)) == 0
    assert read(out)["best"] == best and read(out)["terminal"]
    assert read(out, "decision")["decision"] == "STOP"


def test_promoted_best_survives_later_regression(workflow):
    start(workflow)
    report, invoke, out, votes, _ = workflow
    votes.extend([vote("b"), vote("a")])
    invoke("compare", report(250))
    assert read(out, "decision")["decision"] == "PROMOTE"
    best = read(out)["best"]
    votes.extend([vote("a"), vote("b")])
    invoke("compare", report(350))
    assert read(out)["best"] == best and read(out)["terminal"]
    assert len(read(out)["history"]) == 2


@pytest.mark.parametrize("kind", ["incomplete", "identity", "nochange"])
def test_invalid_or_unchanged_candidate_stops_without_votes(workflow, kind):
    baseline, best = start(workflow)
    report, invoke, out, _, comparisons = workflow
    candidate = baseline if kind == "nochange" else report(250)
    data = json.loads(candidate.read_text())
    if kind == "incomplete":
        data["reviews"].pop()
    elif kind == "identity":
        data["identity"]["model"] = "another-model"
    candidate.write_text(json.dumps(data))
    invoke("compare", candidate)
    assert read(out)["best"] == best and read(out)["terminal"]
    assert not comparisons


def test_cycle_cannot_restore_previously_seen_version(workflow):
    start(workflow)
    report, invoke, out, votes, comparisons = workflow
    votes.extend([vote("b", False), vote("a", False)])
    invoke("compare", report(250))
    best = read(out)["best"]
    invoke("compare", report(150))
    assert read(out)["best"] == best and read(out)["terminal"]
    assert len(comparisons) == 2


def test_three_comparison_cap_retains_latest_best(workflow):
    start(workflow)
    report, invoke, out, votes, comparisons = workflow
    for width in (250, 350, 450):
        votes.extend([vote("b", False), vote("a", False)])
        invoke("compare", report(width))
    state = read(out)
    assert state["terminal"] and state["comparisons"] == 3
    assert len(state["history"]) == 4 and len(comparisons) == 6
    invoke("compare", report(500))
    assert read(out)["best"] == state["best"] and len(comparisons) == 6


@pytest.mark.parametrize("failure", [{"verdict": "b"}, subprocess.TimeoutExpired("codex", 600)])
def test_model_failure_stops_closed(workflow, failure):
    _, best = start(workflow)
    report, invoke, out, votes, _ = workflow
    votes.append(failure)
    invoke("compare", report(250))
    assert read(out)["terminal"] and read(out)["best"] == best
    assert read(out, "decision")["decision"] == "STOP"


def test_pdf_snapshots_preserve_baseline_and_promoted_best(workflow):
    baseline, _ = start(workflow)
    report, invoke, out, votes, _ = workflow
    source = Path(json.loads(baseline.read_text())["documents"][0]["pdf"])
    baseline_bytes = source.read_bytes()
    pinned_baseline = read(out, "manifest")["baseline"]["pdfs"][str(source)]
    baseline_copy = Path(pinned_baseline["path"])
    assert baseline_copy.is_relative_to(out / "pdfs")
    assert baseline_copy.read_bytes() == baseline_bytes
    candidate = report(250)
    candidate_bytes = source.read_bytes()
    votes.extend([vote("b", False), vote("a", False)])
    invoke("compare", candidate)
    best = read(out)["best"]
    pinned_best = Path(read(out)["incumbent"]["pdfs"][str(source)]["path"])
    assert pinned_best.read_bytes() == candidate_bytes
    assert pinned_best != baseline_copy
    votes.extend([vote("a", False), vote("b", False)])
    invoke("compare", report(350))
    assert read(out)["best"] == best
    assert pinned_best.read_bytes() == candidate_bytes
    assert baseline_copy.read_bytes() == baseline_bytes
    assert source.read_bytes() != candidate_bytes
    assert str(pinned_best) in (out / "summary.md").read_text()


def test_promotions_narrow_changed_page_budget_and_record_attempts(workflow):
    start(workflow)
    report, invoke, out, votes, comparisons = workflow
    assert read(out)["budget_by_viewer"] == {"desktop": 2}
    votes.extend([vote("b", False), vote("a", False)] * 2)
    invoke("compare", report(250, rotation=90))
    first = read(out)
    assert first["budget_by_viewer"] == {"desktop": 1}
    assert len(first["trace"][-1]["changed_pages"]) == 2
    votes.extend([vote("b", False), vote("a", False)])
    invoke("compare", report(350, rotation=90))
    promoted = read(out)
    assert promoted["budget_by_viewer"] == {"desktop": 1}
    assert len(comparisons) == 6
    attempt = report(450, rotation=180)
    invoke("compare", attempt)
    stopped = read(out)
    assert stopped["terminal"] and stopped["best"] == promoted["best"]
    assert len(comparisons) == 6
    trace = stopped["trace"][-1]
    assert trace["attempted_candidate"] != promoted["best"]
    assert trace["candidate_report"] == str(attempt)
    assert len(trace["changed_pages"]) == 2
    assert all(row["before"] != row["after"] for row in trace["changed_pages"])
    assert trace["budget_before"] == trace["budget_after"] == {"desktop": 1}
    assert trace["votes"] == [] and trace["next_action"]
    history = (out / "history.md").read_text()
    assert "START" in history and "PROMOTE" in history and "STOP" in history
    assert str(attempt) in history


def test_corrupted_retained_pdf_stops_before_comparison(workflow):
    _, best = start(workflow)
    report, invoke, out, _, comparisons = workflow
    retained = next(iter(read(out)["incumbent"]["pdfs"].values()))
    Path(retained["path"]).write_bytes(b"broken snapshot")
    invoke("compare", report(250))
    assert read(out)["best"] == best and read(out)["terminal"]
    assert not comparisons


def test_failed_reverse_vote_keeps_forward_evidence_in_history(workflow):
    _, best = start(workflow)
    report, invoke, out, votes, comparisons = workflow
    votes.extend([vote("b", False), subprocess.TimeoutExpired("codex", 600)])
    candidate = report(250)
    invoke("compare", candidate)
    state = read(out)
    assert state["best"] == best and state["terminal"]
    assert len(comparisons) == 2
    trace = state["trace"][-1]
    assert trace["candidate_report"] == str(candidate)
    assert trace["attempted_candidate"] and trace["votes"]
    assert "The changed rectangle" in json.dumps(trace["votes"])
    assert "The changed rectangle" in (out / "history.md").read_text()


def test_explicit_page_and_comparison_limits_are_enforced(workflow):
    report, invoke, out, votes, comparisons = workflow
    baseline = report(150)
    invoke(
        "start",
        baseline,
        "--goal",
        "Keep rectangles visible",
        "--page-limit",
        "1",
        "--comparison-limit",
        "1",
    )
    assert read(out)["budget_by_viewer"] == {"desktop": 1}
    assert read(out)["comparison_limit"] == 1
    votes.extend([vote("b", False), vote("a", False)])
    invoke("compare", report(250))
    state = read(out)
    assert state["terminal"] and state["comparisons"] == 1
    assert len(state["history"]) == 2
    invoke("compare", report(350))
    assert read(out)["best"] == state["best"] and len(comparisons) == 2


def test_pass_lock_rejects_concurrent_invocation(workflow):
    import fcntl

    baseline, _ = start(workflow)
    _, invoke, out, _, comparisons = workflow
    before = (out / "state.json").read_bytes()
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="busy"):
            invoke("compare", baseline)
    assert (out / "state.json").read_bytes() == before
    assert comparisons == []


def test_managed_pass_rejects_direct_mutation(workflow):
    report, invoke, out, _, _ = workflow
    baseline = report(150)
    argv = ["start", str(baseline), "--out", str(out), "--goal", "Fixed goal"]
    review_pass.main(argv, managed=True)
    before = (out / "state.json").read_bytes()
    with pytest.raises(ValueError, match="ownership mismatch"):
        invoke("compare", baseline)
    assert (out / "state.json").read_bytes() == before
    assert read(out, "manifest")["managed"] is True


def test_managed_orphan_start_requires_exact_manifest(workflow, monkeypatch):
    report, _, out, _, comparisons = workflow
    baseline = report(150)
    argv = ["start", str(baseline), "--out", str(out), "--goal", "Fixed goal"]
    actual_write = review_pass.write

    def interrupted(path, value):
        if path.name == "state.json":
            raise OSError("simulated interruption")
        actual_write(path, value)

    with monkeypatch.context() as context:
        context.setattr(review_pass, "write", interrupted)
        with pytest.raises(OSError):
            review_pass.main(argv, managed=True)
    frozen = (out / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="orphan manifest differs"):
        review_pass.main([*argv[:-1], "Different goal"], managed=True)
    assert (out / "manifest.json").read_bytes() == frozen
    assert not (out / "state.json").exists()
    assert review_pass.main(argv, managed=True) == 0
    assert (out / "manifest.json").read_bytes() == frozen
    assert len(read(out)["trace"]) == 1
    assert comparisons == []


def test_render_decision_restores_artifacts_without_state_mutation(workflow):
    _, _ = start(workflow)
    _, _, out, _, _ = workflow
    state = read(out)
    before = (out / "state.json").read_bytes()
    names = ("decision.json", "decision-01.json", "summary.md", "history.md")
    expected = {name: (out / name).read_bytes() for name in names}
    for name in names:
        (out / name).write_text("interrupted artifact")
    review_pass.render_decision(out, state)
    assert (out / "state.json").read_bytes() == before
    assert {name: (out / name).read_bytes() for name in names} == expected


def test_first_disagreement_stops_further_pairs_and_retains_report(workflow):
    start(workflow)
    report, invoke, out, votes, comparisons = workflow
    votes.extend([vote("tie"), vote("a")])
    candidate = report(250, rotation=90)
    saved = candidate.read_bytes()
    invoke("compare", candidate)
    result = read(out, "decision")
    assert result["decision"] == "STOP"
    assert len(result["changed_pages"]) == 2
    assert len(result["votes"]) == 1 and len(comparisons) == 2
    candidate.write_text("{}")
    assert Path(result["snapshot"]).read_bytes() == saved

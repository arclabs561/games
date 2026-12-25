"""Exercise the real page pipeline and substitute only the model boundary."""

import asyncio
import json
import shutil
from collections import Counter
from types import SimpleNamespace

import pytest
from pydantic_ai import BinaryContent, CachePoint

from tools import review_model, review_pages
from tools import review_samples as samples

pytestmark = pytest.mark.pdf
PDF = review_pages.ROOT / "boggle/boggle-phone.pdf"


def finding(text="Path crosses the letter", severity="warning", page=1):
    return dict(
        page=page,
        problem=text,
        location="Board",
        evidence="C to U",
        action="Move arrow",
        severity=severity,
    )


def group(ids, verdict="supported"):
    return dict(ids=ids, verdict=verdict, kind="fix", reason="Compare the first two squares.")


class Provider:
    def __init__(self):
        self.starts = []
        self.replies = {}
        self.calls = Counter()
        self.merge = None
        self.contexts = []
        self.active = self.peak = 0

    def agent(self, model, **kwargs):
        self.starts.append(model)
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def run(self, content, *, conversation_id, usage, usage_limits):
        assert usage_limits.request_limit == 1
        self.contexts.append((conversation_id, content))
        usage.requests += 1
        usage.input_tokens += 2000
        usage.output_tokens += 25
        if content[0].startswith(samples.CHECK):
            payload = json.loads(content[-1])
            output = self.merge if self.merge is not None else {"groups": [group(list(payload))]}
        else:
            slot = int(content[-1].split("/")[1].split(".")[0])
            self.calls[slot] += 1
            if slot == 1 and self.calls[slot] == 1:
                assert self.active == 0
            else:
                usage.cache_read_tokens += 1536
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0)
            self.active -= 1
            reply = self.replies.get(slot, [finding()])
            if isinstance(reply, Exception):
                raise reply
            if callable(reply):
                reply = reply(self.calls[slot])
            output = {
                "pages_checked": [1] if "without seeing the solution" in content[-1] else [1, 2],
                "observation": "On physical page 1, C connects to U in the diagram.",
                "findings": reply,
            }
        return SimpleNamespace(output=output, response=SimpleNamespace(model_name="vision"))


@pytest.fixture
def provider(monkeypatch):
    if not all(shutil.which(t) for t in ("pdftoppm", "pdfinfo")):
        pytest.skip("Requires Poppler")
    backend = Provider()
    monkeypatch.setattr(review_model, "Agent", backend.agent)
    return backend


def run(tmp_path, *options, expected=0, live=True):
    args = [str(PDF), "--pages", "1-2", "--out", str(tmp_path), "--jobs", "2"]
    code = samples.main([*args, *options, *(["--live"] if live else [])])
    assert code == expected
    path = tmp_path / ("diagnostics.json" if live else "plan.json")
    return json.loads(path.read_text())


def test_prefix_warmup_parallelism_and_incremental_resume(tmp_path, provider):
    plan = run(tmp_path, live=False)
    assert not provider.starts and plan["missing_samples"] == 4
    assert plan["max_calls"] == 10
    result = run(tmp_path, "--samples", "4")
    assert result["complete"] and provider.peak == 2
    reads = provider.contexts[:-1]
    assert len(reads) == 4 and len(provider.starts) == 2
    first_id, first = reads[0]
    assert all(cid == first_id and parts[:-1] == first[:-1] for cid, parts in reads)
    assert len({parts[-1] for _, parts in reads}) == 4
    assert "CUP" in first[0] and "375x760" in first[0] and '"3":' not in first[0]
    assert len(first) == 5
    assert all(isinstance(i, BinaryContent) and i.data.startswith(b"\x89PNG") for i in first[1:3])
    assert result["work"]["cache_read_tokens"] == 3 * 1536
    assert result["work"]["calls"] == 5
    assert provider.contexts[-1][0] != first_id
    assert result["batches"][0]["issues"][0]["support"] == 4
    assert run(tmp_path, live=False)["max_calls"] == 0
    resumed = run(tmp_path)
    assert resumed["work"]["calls"] == 0 and resumed["work"]["local_hits"] == 5
    assert len(provider.starts) == 2
    extended = run(tmp_path, "--samples", "5")
    # The fifth reading reports an exact duplicate. It cannot change the checker input.
    assert extended["work"]["calls"] == 1
    assert provider.calls == {i: 1 for i in range(1, 6)}
    assert extended["batches"][0]["issues"][0]["support"] == 5


def test_reference_only_invalidates_checker_and_keeps_dissent(tmp_path, provider):
    provider.replies = {
        1: [finding(), finding(severity="note")],
        2: [finding("Arrow obscures the C"), finding("Rule wrong", "error")],
        3: [],
    }
    candidates = {
        f"{i}.{j}": {"sample": i, **item}
        for i, row in provider.replies.items()
        for j, item in enumerate(row, 1)
    }
    payload, _ = samples.anonymize(candidates)
    lone_id = next(k for k, v in payload.items() if v["severity"] == "error")
    other = [k for k in payload if k != lone_id]
    provider.merge = {"groups": [group(other), group([lone_id], "uncertain")]}
    batch = run(tmp_path, "--samples", "3")["batches"][0]
    concern, lone = batch["issues"]
    assert concern["support"] == 2 and concern["successful"] == 3
    assert concern["severity_votes"] == {"warning": 2}
    assert lone["support"] == 1 and lone["severity"] == "error"
    reference = tmp_path / "rules.txt"
    reference.write_text("A die has separate Qu and U faces.")
    provider.merge["groups"][1]["verdict"] = "refuted"
    checked = run(tmp_path, "--samples", "3", "--reference", str(reference))
    assert checked["work"]["calls"] == 1
    assert checked["batches"][0]["issues"][1]["verdict"] == "refuted"
    assert reference.read_text() in provider.contexts[-1][1][0]
    assert all(reference.read_text() not in p[0] for _, p in provider.contexts[:-1])
    assert (tmp_path / "summary.md").read_text().count("Proposed change") == 1


def test_failure_retry_and_unmerged_findings(tmp_path, provider):
    provider.replies[1] = lambda n: [finding(page=8 if n == 1 else 1)]
    provider.replies[2] = RuntimeError("sensitive request detail")
    provider.merge = {"groups": []}
    result = run(tmp_path, "--samples", "3", expected=1)
    assert not result["complete"] and result["work"]["calls"] == 6
    batch = result["batches"][0]
    assert batch["successful"] == 2
    assert set(batch["unmerged"]) == {"1.1", "3.1"}
    assert batch["check"]["status"] == "invalid"
    assert result["work"]["unreported"] == 1
    assert "sensitive" not in json.dumps(result)
    assert "Grouping failed" in (tmp_path / "summary.md").read_text()
    provider.merge = None
    partial = run(tmp_path, "--samples", "3", expected=1)
    issue = partial["batches"][0]["issues"][0]
    assert (issue["successful"], issue["support"]) == (2, 2)
    provider.replies[2] = []
    recovered = run(tmp_path, "--samples", "3")
    assert recovered["complete"]
    assert recovered["batches"][0]["issues"][0]["successful"] == 3
    assert provider.calls == {1: 2, 2: 3, 3: 1}


def test_cache_integrity_new_series_and_provider(tmp_path, provider):
    provider.replies = {1: [], 2: []}
    result = run(tmp_path, "--samples", "2")
    assert result["work"]["calls"] == 2 and "check" not in result["batches"][0]
    key = result["batches"][0]["samples"][1]["key"]
    path = tmp_path / "samples" / f"{key}.json"
    data = json.loads(path.read_text())
    data["result"]["findings"] = [finding()]
    path.write_text(json.dumps(data))
    assert run(tmp_path, "--samples", "2")["work"]["calls"] == 1
    for pair in [
        ("--series", "b"),
        ("--goal", "Trace CUP"),
        ("--viewer", "desktop"),
        ("--model", "openrouter:test/vision"),
    ]:
        report = run(tmp_path, "--samples", "2", *pair)
        assert report["work"]["calls"] == 2
    assert isinstance(provider.contexts[-1][1][-2], CachePoint)


@pytest.mark.parametrize(
    "groups",
    [
        [],
        [group([]), group(["a"]), group(["b"])],
        [group(["a", "a"]), group(["b"])],
        [group(["a", "c"])],
        [group(["a", "b"])],
    ],
)
def test_merge_must_partition_one_page_at_a_time(groups):
    with pytest.raises(ValueError):
        samples.valid_check({"groups": groups}, {"a": finding(), "b": finding(page=2)})


@pytest.mark.parametrize(
    "pages, findings",
    [
        ([1, 1], []),
        ([1], []),
        ([True, 2], []),
        ([1, 2], [finding(), finding()]),
        ([1, 2], [finding(" ")]),
        ([1, 2], [finding(page=3)]),
    ],
)
def test_no_false_coverage(pages, findings):
    with pytest.raises(ValueError):
        samples.valid_read(
            {"pages_checked": pages, "observation": "Page 1 shows CUP.", "findings": findings},
            [1, 2],
            1,
        )


def test_checker_receives_no_slot_numbers_or_exact_duplicates():
    first, second = finding(), finding("Two starts")
    rows = {
        "1.1": {"sample": 1, **first},
        "2.1": {"sample": 2, **second},
        "3.1": {"sample": 3, **first},
    }
    payload, keys = samples.anonymize(rows)
    assert set(payload) == {"F1", "F2"}
    assert all("sample" not in item for item in payload.values())
    assert sorted(keys.values()) == [["1.1", "3.1"], ["2.1"]]
    assert samples.anonymize(dict(reversed(list(rows.items()))))[0] == payload


def test_pdf_change_during_sampling_cannot_publish_a_complete_report(tmp_path, provider):
    pdf = tmp_path / "boggle.pdf"
    shutil.copyfile(PDF, pdf)

    def edit(_):
        pdf.write_bytes(pdf.read_bytes() + b"\n% rebuilt")
        return []

    provider.replies[1] = edit
    with pytest.raises(ValueError, match="PDF changed"):
        samples.main(
            [str(pdf), "--out", str(tmp_path), "--live", "--samples", "1", "--pages", "1-2"]
        )
    assert not (tmp_path / "diagnostics.json").exists()


def test_only_selected_text_and_pixel_changes_invalidate_samples(tmp_path, provider, monkeypatch):
    from tests.test_review_batching import write_pages

    pdf = tmp_path / "fixture.pdf"
    write_pages(pdf)
    monkeypatch.setattr("tests.test_review_samples.PDF", pdf)
    provider.replies[1] = []
    first = run(tmp_path, "--samples", "1")
    assert first["documents"][0]["text"]["1"]["characters"] == 0
    write_pages(pdf, changed=True)
    assert run(tmp_path, "--samples", "1")["work"]["calls"] == 1
    # Same rendered pages but a different text layer.
    real_extract = samples.extract
    monkeypatch.setattr(
        samples, "extract", lambda doc: {**real_extract(doc), 2: "new transcription"}
    )
    assert run(tmp_path, "--samples", "1")["work"]["calls"] == 1


def test_viewer_specific_batch_limits_and_selections(tmp_path, provider):
    plan = run(tmp_path, "--pages", "1-4,6", "--batch-size", "3", live=False)
    assert [b["pages"] for b in plan["batches"]] == [[1, 2], [3, 4, 6]]
    plan = run(tmp_path, "--batch-size", "1", live=False)
    assert [b["pages"] for b in plan["batches"]] == [[1], [2]]
    with pytest.raises(SystemExit):
        run(tmp_path, "--jobs", "0")
    assert not provider.starts


def test_paired_hint_reuses_baseline_without_leaking(tmp_path, provider):
    run(tmp_path, "--samples", "2")
    original = list(provider.contexts)
    hint = "The arrow may cross the wrong square."
    report = run(tmp_path, "--samples", "2", "--hint", hint)
    rows = report["batches"][0]["samples"]
    assert [(r["sample"], r["pair"], r["arm"]) for r in rows] == [
        (1, 1, "baseline"),
        (2, 1, "hinted"),
        (3, 2, "baseline"),
        (4, 2, "hinted"),
    ]
    assert all(r["status"] == "cached" for r in rows[::2])
    fresh = provider.contexts[len(original) :]
    assert report["hint"] == hint and report["work"]["calls"] == 2
    for _, parts in fresh:
        assert parts[:-1] == original[0][1][:-1]
        assert hint in parts[-1] and "hypothesis" in parts[-1]
    assert all(hint not in str(parts) for _, parts in original)
    assert (tmp_path / "index.html").is_file()
    assert (tmp_path / "distribution.json").is_file()


def test_reader_checker_defaults_and_explicit_override(tmp_path, provider):
    result = run(tmp_path)
    assert provider.starts == ["openai-codex:gpt-6-luna", review_model.DEFAULT]
    assert result["check_model"] == review_model.DEFAULT
    provider.starts.clear()
    run(tmp_path, "--model", "openrouter:test/vision")
    assert provider.starts == ["openrouter:test/vision"] * 2
    provider.starts.clear()
    run(tmp_path, "--model", "openrouter:test/vision", "--check-model", "openai-codex:other")
    assert provider.starts == ["openai-codex:other"]


@pytest.mark.parametrize("view", ["image", "text"])
def test_mixed_before_checker_only_sees_supplied_modalities(tmp_path, provider, view):
    result = run(tmp_path, "--samples", "2", "--views", f"{view},before", "--answer-page", "2")
    parts = provider.contexts[-1][1]
    assert parts[0].startswith(samples.CHECK)
    assert "No separate transcription" not in parts[0]
    pictures = [p for p in parts if isinstance(p, BinaryContent)]
    assert len(pictures) == (1 if view == "text" else 2)
    text_section = parts[0].split("Extracted text by page:")[1]
    assert ('"2":' in text_section) == (view == "text")
    assert result["complete"]


def test_paired_adaptive_stops_after_complete_pairs(tmp_path, provider):
    provider.replies = {i: [] for i in range(1, 10)}
    result = run(
        tmp_path,
        "--samples",
        "9",
        "--hint",
        "Look for missing rules.",
        "--adaptive",
        "--wave-size",
        "1",
        "--patience",
        "2",
    )
    batch = result["batches"][0]
    assert batch["stop"] == "no_new_supported_findings"
    assert len(batch["samples"]) == 4
    assert [w["through"] for w in batch["waves"]] == [2, 4]


def test_rejection_applied_on_cached_sampler_run(tmp_path, provider):
    from tools import review_dispositions

    report = run(tmp_path)
    issue = report["batches"][0]["issues"][0]
    review_dispositions.reject(
        report, issue["id"], "Legal diagonal move", tmp_path / "dispositions.json"
    )
    repeated = run(tmp_path)
    assert repeated["work"]["calls"] == 0
    retained = repeated["batches"][0]["issues"][0]
    assert retained["disposition"] == "rejected"
    assert retained["disposition_reason"] == "Legal diagonal move"


def test_benchmark_plan_is_offline(tmp_path, provider):
    assert samples.main(["--benchmark", "--out", str(tmp_path), "--samples", "1"]) == 0
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["benchmark"] and len(plan["batches"]) == 7
    assert not provider.starts
    assert all(b["samples"][0]["pages"] == [1] for b in plan["batches"])


@pytest.mark.parametrize("observation", [None, "", "   "])
def test_observation_required_even_without_findings(observation):
    raw = {"pages_checked": [1, 2], "findings": []}
    if observation is not None:
        raw["observation"] = observation
    with pytest.raises(ValueError):
        samples.valid_read(raw, [1, 2], 8)


def test_empty_findings_preserve_observation_in_summary(tmp_path, provider):
    provider.replies = {1: [], 2: []}
    report = run(tmp_path, "--samples", "2", "--hint", "Where is CUP drawn?")
    assert report["batches"][0]["issues"] == []
    text = (tmp_path / "summary.md").read_text()
    assert text.count("On physical page 1, C connects to U") == 4
    reads = [parts for _, parts in provider.contexts]
    assert all("In observation" in p[0] for p in reads)
    assert all("Where is CUP drawn?" not in p[-1] for p in reads if "hypothesis" not in p[-1])
    assert all(
        "Explicitly answer it in observation" in p[-1] for p in reads if "hypothesis" in p[-1]
    )


def test_text_only_checker_has_no_image_claim(tmp_path, provider):
    run(tmp_path, "--samples", "2", "--views", "text")
    parts = provider.contexts[-1][1]
    assert not any(isinstance(p, BinaryContent) for p in parts)
    assert "Images in order" not in parts[0]
    assert "Text alone" in parts[0]


def test_multiplex_focus_hints_repeats_and_shared_jobs(tmp_path, provider, monkeypatch):
    extracted = []
    original = samples.extract

    def tracked(doc):
        extracted.append(doc["pdf"])
        return original(doc)

    monkeypatch.setattr(samples, "extract", tracked)
    questions = ["Can I trace the word?", "Are the rules clear?"]
    hints = ["Check the diagonal.", "Check repeated squares."]
    options = ["--repeats", "2", "--perspectives", "novice,editor"]
    for question in questions:
        options += ["--focus", question]
    for hint in hints:
        options += ["--hint", hint]
    plan = run(tmp_path, *options, live=False)
    assert plan["planned_readings"] == 24 and plan["max_calls"] == 52
    assert plan["tasks_per_focus"] == 4 and plan["arms_per_task"] == 3
    extracted.clear()
    result = run(tmp_path, *options)
    assert len(extracted) == 1
    assert result["focuses"] == questions and result["hints"] == hints
    assert result["focus"] is None and result["hint"] is None
    assert [b["focus"] for b in result["batches"]] == questions
    assert len(provider.starts) == 2 and provider.peak == 2
    assert result["work"]["calls"] == 26
    for batch in result["batches"]:
        rows = batch["samples"]
        assert [r["sample"] for r in rows] == list(range(1, 13))
        assert [r["pair"] for r in rows] == [i for i in range(1, 5) for _ in range(3)]
        assert [r["hint"] for r in rows] == [None, *hints] * 4
    checks = [p for _, p in provider.contexts if p[0].startswith(samples.CHECK)]
    assert len(checks) == 2
    for _, parts in provider.contexts:
        assert not any(h in parts[0] for h in hints)
        assert sum(h in parts[-1] for h in hints) <= 1
    before = len(provider.contexts)
    resumed = run(tmp_path, *options)
    assert resumed["work"]["calls"] == 0 and len(provider.contexts) == before


def test_adding_hint_preserves_existing_arm_keys(tmp_path, provider):
    first = run(tmp_path, "--samples", "2", "--hint", "Check the arrow.")
    second = run(
        tmp_path, "--samples", "2", "--hint", "Check the arrow.", "--hint", "Check the label."
    )
    old = {(r["pair"], r["hint"]): r["key"] for r in first["batches"][0]["samples"]}
    rows = second["batches"][0]["samples"]
    for row in rows:
        if (row["pair"], row["hint"]) in old:
            assert row["key"] == old[row["pair"], row["hint"]]
            assert row["status"] == "cached"
    assert second["work"]["calls"] == 2


@pytest.mark.parametrize(
    "options",
    [
        ["--focus", "", "--focus", "Valid"],
        ["--focus", "Same", "--focus", " Same "],
        ["--hint", "Same", "--hint", "Same"],
        ["--repeats", "0"],
        ["--repeats", "2", "--samples", "4"],
        ["--samples", "64", *[v for i in range(8) for v in ("--hint", str(i))]],
    ],
)
def test_multiplex_validation_precedes_calls(tmp_path, provider, options):
    with pytest.raises(SystemExit):
        run(tmp_path, *options)
    assert not provider.starts

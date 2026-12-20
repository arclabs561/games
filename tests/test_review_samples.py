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
    return dict(ids=ids, verdict=verdict, reason="Compare the first two squares.")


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
            assert not self.active
            output = self.merge if self.merge is not None else {"groups": [group(list(payload))]}
        else:
            slot = int(content[-1].split("/")[1].split(".")[0])
            self.calls[slot] += 1
            if slot == 1:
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
            output = {"pages_checked": [1, 2], "findings": reply}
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
        samples.valid_read({"pages_checked": pages, "findings": findings}, [1, 2], 1)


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

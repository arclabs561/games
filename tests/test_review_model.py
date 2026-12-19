"""Check provider selection, schema, accounting and request isolation without credentials."""

import asyncio
import json
import re
from copy import deepcopy
from types import SimpleNamespace

import pytest
from pydantic_ai import Agent, BinaryContent, NativeOutput, StructuredDict
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from tests.test_review_pages import agent as agent
from tests.test_review_pages import invoke as invoke
from tools import review_model, review_pages


@pytest.fixture
def provider(monkeypatch):
    sessions, calls = [], []

    class Offline:
        def __init__(self, model, *, output_type, retries, model_settings):
            assert isinstance(output_type, NativeOutput)
            assert retries == 0 and model_settings["timeout"] > 0
            self.model = model
            sessions.append(model)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def run(self, content, *, usage_limits, usage):
            prompt, *images = content
            assert usage_limits.request_limit == 1
            assert all(isinstance(i, BinaryContent) and i.media_type == "image/png" for i in images)
            calls.append(self.model)
            if "unavailable" in self.model:
                raise RuntimeError("sensitive request details")
            match = re.search(r"pages (\[[\d, ]+\])", prompt)
            assert match is not None
            pages = json.loads(match[1])
            assert len(pages) == len(images)
            usage.input_tokens += 128
            usage.output_tokens += 14
            usage.requests += 1
            return SimpleNamespace(
                output={
                    "pages": [
                        {"page": n, "assessment": "No clipping", "findings": []} for n in pages
                    ]
                },
                response=SimpleNamespace(model_name=self.model.split(":", 1)[1]),
                usage=SimpleNamespace(input_tokens=128, output_tokens=14, requests=1),
            )

    monkeypatch.setattr(review_model, "Agent", Offline)
    return sessions, calls


def test_one_agent_no_cli_per_run_and_provider_specific_cache(provider, invoke, agent):
    sessions, calls = provider
    for model in [review_model.DEFAULT, "openrouter:example/vision"]:
        code, report, _ = invoke("--model", model)
        assert code == 0 and report["identity"]["model"] == model
        assert report["work"]["usage"] == {"input_tokens": 384, "output_tokens": 42, "requests": 3}
        assert calls.count(model) == 3 and sessions.count(model) == 1
        assert {r["usage"]["resolved_model"] for r in report["reviews"]} == {model.split(":", 1)[1]}
        _, cached, _ = invoke("--model", model)
        assert cached["work"]["usage"]["requests"] == 0
        assert calls.count(model) == 3 and sessions.count(model) == 1
    assert agent[0] == []


def test_failed_provider_never_falls_back_or_leaks(provider, invoke, agent):
    model = "openrouter:example/unavailable"
    code, report, summary = invoke("--model", model)
    assert code and not report["complete"]
    assert report["work"]["usage"]["unreported"] == 3
    assert "Usage incomplete for 3 calls" in summary
    assert "sensitive request details" not in json.dumps(report) + summary
    assert provider[1] == [model] * 3 and agent[0] == []


@pytest.mark.parametrize("recover", [False, True])
def test_native_invalid_output_retries_and_preserves_usage(tmp_path, recover):
    calls = []

    def respond(messages, info):
        calls.append(messages)
        text = "invalid JSON containing sensitive document content"
        if recover and len(calls) == 2:
            text = json.dumps({"pages": [{"page": 1, "assessment": "Clear", "findings": []}]})
        return ModelResponse(
            parts=[TextPart(text)], usage=RequestUsage(input_tokens=100, output_tokens=20)
        )

    native_agent = Agent(
        FunctionModel(respond),
        output_type=NativeOutput(StructuredDict(deepcopy(review_pages.SCHEMA))),
        retries=0,
    )
    (tmp_path / "cache").mkdir()
    options = SimpleNamespace(
        out=tmp_path, model=review_model.DEFAULT, version="test", batch_size=None, dry_run=False
    )
    task = ("math", tmp_path / "paper.pdf", [1], [], {"mode": "desktop"})
    row = asyncio.run(review_pages.review(task, options, native_agent))
    assert len(calls) == row["calls"] == 2
    assert row["status"] == ("reviewed" if recover else "failed")
    assert row["usage"]["input_tokens"] == 200
    assert row["usage"]["output_tokens"] == 40
    assert row["usage"]["requests"] == 2
    assert row["usage"].get("unreported", 0) == 0
    assert "sensitive document content" not in json.dumps(row)


def test_transport_failure_marks_usage_incomplete():
    async def unavailable(messages, info):
        raise ConnectionError("sensitive provider details")

    native_agent = Agent(FunctionModel(unavailable), retries=0)
    stats = {}
    with pytest.raises(RuntimeError, match="Visual judge failed") as caught:
        asyncio.run(review_model.ask(native_agent, "review", [], stats))
    assert "sensitive provider details" not in str(caught.value)
    assert stats["unreported"] == 1
    assert stats["input_tokens"] == stats["output_tokens"] == 0


def test_meter_totals_include_era_and_votes_without_counting_cache_hits(
    invoke, provider, tmp_path, monkeypatch
):
    from tests.test_review_batching import write_pages

    def request(prompt, images, schema, model, stats):
        stats.update(input_tokens=100, output_tokens=12, requests=1)
        if "verdict" in schema["properties"]:
            return {"verdict": "tie", "goals_met": False, "evidence": "Unclear."}
        return {"era": "same", "evidence": "Same task.", "preserve": "Caption."}

    monkeypatch.setattr(review_pages, "request_json", request)
    history = tmp_path / "test-history"
    pdf = tmp_path / "example-phone.pdf"
    options = (
        "--pages",
        "1-6",
        "--model",
        review_model.DEFAULT,
        "--goal",
        "Find a dot",
        "--history",
        str(history),
    )
    write_pages(pdf)
    invoke(*options, pdfs=(pdf,))
    assert json.loads((history / "last-run.json").read_text())["calls"] == 3
    write_pages(pdf, changed=True)
    invoke(*options, pdfs=(pdf,))
    summary = json.loads((history / "last-run.json").read_text())
    assert summary["calls"] == 6 and summary["images"] == 11
    assert summary["stages"]["era"]["input_tokens"] == 100
    assert summary["stages"]["pages"]["input_tokens"] == 384
    assert summary["stages"]["pairs"]["input_tokens"] == 200
    invoke(*options, pdfs=(pdf,))
    assert json.loads((history / "last-run.json").read_text())["calls"] == 0

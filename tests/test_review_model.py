"""Check provider selection, schema, accounting and request isolation without credentials."""

import json
import re
from types import SimpleNamespace

import pytest
from pydantic_ai import BinaryContent, NativeOutput

from tests.test_review_pages import agent as agent
from tests.test_review_pages import invoke as invoke
from tools import review_model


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

        async def run(self, content, *, usage_limits):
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
    assert "sensitive request details" not in json.dumps(report) + summary
    assert provider[1] == [model] * 3 and agent[0] == []

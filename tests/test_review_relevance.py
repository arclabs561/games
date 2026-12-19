import asyncio
from contextlib import asynccontextmanager

import pytest

from tools import review_relevance as review


@pytest.fixture
def source(tmp_path):
    (tmp_path / "README.md").write_text("## Studies\n**[EV Nova](ev_nova/)** · Trade a load.\n")
    (tmp_path / "QUESTIONS.md").write_text(
        "## EV Nova\n\nWhich route earns more?\n[Study](ev_nova/README.md)\n"
    )
    (tmp_path / "ev_nova").mkdir()
    (tmp_path / "ev_nova/README.md").write_text("# EV Nova\nA landing takes time.\n")
    return tmp_path


def test_preview_and_bad_path(source, monkeypatch):
    monkeypatch.setattr(review.review_model, "session", lambda *a: pytest.fail("offline call"))
    report = asyncio.run(review.run(source, [], source / "out"))
    assert report["coverage"]["preview"] == 1
    bad = asyncio.run(review.run(source, ["../outside"], source / "out"))
    assert bad["games"][0]["code"] == "unknown_game"


def test_every_indexed_game_has_a_question_and_study(tmp_path):
    report = asyncio.run(review.run(review.ROOT, [], tmp_path))
    assert report["coverage"]["failed"] == 0
    assert report["coverage"]["preview"] == 18
    assert {row["game"] for row in report["games"]} == set(review.inventory(review.ROOT)[1])


def test_link_must_stay_inside_the_game(source):
    (source / "QUESTIONS.md").write_text("## EV Nova\n[Study](ev_nova/../README.md)\n")
    report = asyncio.run(review.run(source, [], source / "out"))
    assert report["games"][0]["code"] == "invalid_study_link"


def test_chapter_mapping(source):
    (source / "c08.typ").write_text('#start(8,"Escape Velocity Nova","Trade?")\nEntire chapter.')
    chapters = review.chapter_map(source)
    assert chapters["evnova"][0] == "c08.typ"
    entries, questions = review.inventory(source)
    prompt, _, coverage = review.material(
        source, "ev_nova", entries["ev_nova"], questions["ev_nova"], chapters
    )
    assert "Entire chapter." in prompt
    assert coverage["chapter"] == "c08.typ"
    with pytest.raises(ValueError, match="chapter_missing"):
        review.material(source, "ev_nova", entries["ev_nova"], questions["ev_nova"], {})


def test_mock_cache_and_exact_quotes(source, monkeypatch):
    calls = []

    @asynccontextmanager
    async def session(*args):
        yield object()

    async def ask(agent, prompt, images, stats):
        assert images == []
        calls.append(prompt)
        stats["requests"] = 1
        return {
            **dict.fromkeys(review.FIELDS, "A specific trade choice"),
            "disposition": "reframe",
            "question_quote": "Which route earns more?",
            "study_quote": "A landing takes time.",
        }

    monkeypatch.setattr(review.review_model, "session", session)
    monkeypatch.setattr(review.review_model, "ask", ask)
    out = source / "out"
    first = asyncio.run(review.run(source, [], out, live=True))
    assert first["coverage"]["reviewed"] == 1
    second = asyncio.run(review.run(source, [], out, live=True))
    assert second["coverage"]["cached"] == 1
    assert len(calls) == 1
    cache = next(out.glob("ev_nova-*.json"))
    cache.write_text("{}")
    asyncio.run(review.run(source, [], out, live=True))
    assert len(calls) == 2
    (source / "ev_nova/README.md").write_text("# New study\nNo matching quotation exists.")
    third = asyncio.run(review.run(source, [], out, live=True))
    assert third["games"][0]["code"] == "unverifiable_quote"
    assert len(calls) == 3


def test_changed_chapter_requires_fresh_chapter_quote(source, monkeypatch):
    @asynccontextmanager
    async def session(*args):
        yield object()

    async def ask(*args):
        return {
            **dict.fromkeys(review.FIELDS, "A specific trade choice"),
            "disposition": "keep",
            "question_quote": "Which route earns more?",
            "study_quote": "A landing takes time.",
        }

    monkeypatch.setattr(review.review_model, "session", session)
    monkeypatch.setattr(review.review_model, "ask", ask)
    out = source / "out"
    path = source / "c16.typ"
    heading = '#start(16,"Escape Velocity Nova","Trade?")\n'
    path.write_text(heading + "Which route earns more?")
    first = asyncio.run(review.run(source, [], out, chapters=source, live=True))
    assert first["games"][0]["study_source"] == "ev_nova/README.md"
    assert "c16.typ" in (out / "summary.md").read_text()
    path.write_text(heading + "Can I make payroll?")
    second = asyncio.run(review.run(source, [], out, chapters=source, live=True))
    assert first["games"][0]["key"] != second["games"][0]["key"]
    # The old quote still occurs in QUESTIONS.md. That cannot validate a chapter.
    assert second["games"][0]["code"] == "unverifiable_quote"

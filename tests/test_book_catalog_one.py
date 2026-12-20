"""Single-paper dispatch shares the catalog builder, including exceptional sources."""

import importlib
import subprocess

import pytest

catalog = importlib.import_module("book.catalog")


@pytest.fixture
def commands(monkeypatch):
    calls = []
    monkeypatch.setattr(
        catalog.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs))
    )
    return calls


@pytest.mark.parametrize("slug", [row.slug for row in catalog.catalog()])
def test_one_paper_builds_only_its_editions_and_required_figure(slug, commands):
    catalog.main(["paper", slug])
    expected = [(f"{slug}/{slug}.typ", "--all")]
    if slug == "erase":
        expected = [("erase/paper/erase.typ", "--all")]
    if slug == "hanabi":
        expected.insert(0, ("hanabi/figures/last-draw.typ", "--svg"))
    assert [(args[-2], args[-1]) for args, _ in commands] == expected
    for args, kwargs in commands:
        assert args[:4] == ["uv", "run", "--locked", "tools/typst_vendor.py"]
        assert kwargs == {"cwd": catalog.ROOT, "check": True}


def test_whole_catalog_keeps_figure_all_papers_and_both_booklets(commands):
    catalog.main(["papers"])
    expected = [("hanabi/figures/last-draw.typ", "--svg")]
    expected += [
        (str(catalog.source(catalog.ROOT, row.slug).relative_to(catalog.ROOT)), "--all")
        for row in catalog.catalog()
    ]
    expected += [(f"docs/{name}.typ", "--all") for name in ("puzzles", "notebooks")]
    assert [(args[-2], args[-1]) for args, _ in commands] == expected


@pytest.mark.parametrize(
    "args", [["paper"], ["paper", "unknown"], ["papers", "maps"], ["examples", "maps"]]
)
def test_bad_cli_arguments_never_start_builds(args, commands):
    with pytest.raises(SystemExit) as exc:
        catalog.main(args)
    assert exc.value.code == 2
    assert commands == []


def test_compile_failure_stops_before_later_outputs(monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(catalog.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        catalog.main(["paper", "hanabi"])

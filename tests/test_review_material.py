import json
import shutil

import pytest

from tests.test_review_samples import PDF, Provider, run
from tools import review_material, review_model, review_samples


def test_reader_context_and_checker_reference_are_separate(tmp_path, monkeypatch):
    if not all(shutil.which(tool) for tool in ("pdfinfo", "pdftoppm")):
        pytest.skip("Poppler is required for real page images")
    provider = Provider()
    monkeypatch.setattr(review_model, "Agent", provider.agent)
    context = tmp_path / "readers.md"
    context.write_text("Readers have not seen the alphabet puzzle.")
    key = tmp_path / "answers.txt"
    key.write_text("Secret solution for checking only.")
    opts = [
        "--skill",
        "mathematical-exposition#Diagrams",
        "--skill",
        "typst-paper-pipeline#Layout",
        "--context",
        str(context),
        "--reference",
        str(key),
        "--samples",
        "1",
        "--focus",
        "Can a reader trace the word?",
    ]
    plan = run(tmp_path, *opts, live=False)
    assert not provider.starts
    assert [m["section"] for m in plan["materials"]] == ["Diagrams", "Layout", None]
    assert context.read_text() not in json.dumps(plan)
    assert plan["reference"]["name"] == key.name
    result = run(tmp_path, *opts)
    first = result["batches"][0]["issues"][0]["id"]
    (_, read), (_, check) = provider.contexts
    for prompt in [read[0], check[0]]:
        assert context.read_text() in prompt
        assert "## Diagrams" in prompt and "## Layout" in prompt
        assert "## Build" not in prompt
    assert key.read_text() in check[0] and key.read_text() not in read[0]
    assert run(tmp_path, *opts)["work"]["calls"] == 0
    context.write_text("Readers have tried the puzzle.")
    updated = run(tmp_path, *opts)
    assert updated["work"]["calls"] == 2
    assert updated["batches"][0]["issues"][0]["id"] != first


def test_explicit_files_and_changed_excerpts(tmp_path):
    skill = tmp_path / "SKILL.md"
    skill.write_text("## Rules\nCheck bounds.\n## Commands\nSkip this.")
    context = tmp_path / "note.txt"
    context.write_text("left to right")
    items = review_material.load([f"{skill}#Rules"], [context])
    assert "Skip this" not in review_material.prompt(items)
    assert "Check bounds" in review_material.prompt(items)
    skill.write_text("## Rules\nCheck bounds.\n## Commands\nAn unrelated change.")
    review_material.verify(items)
    context.write_text("right to left")
    with pytest.raises(ValueError, match="changed"):
        review_material.verify(items)


@pytest.mark.parametrize(
    "spec", ["unknown", "mathematical-exposition#Missing", "../bad", "typst-paper-pipeline#"]
)
def test_unknown_skill_fails_before_reading_or_sending(tmp_path, spec):
    with pytest.raises(SystemExit):
        review_samples.main([str(PDF), "--out", str(tmp_path), "--skill", spec, "--live"])
    assert not (tmp_path / "samples").exists()

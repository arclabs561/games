"""Exercise review coverage with real PDF rendering and an offline model boundary."""

import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from pypdf import PdfReader

from tools import review_pages

pytestmark = pytest.mark.pdf
PDF = Path(__file__).resolve().parents[1] / "cannonballs/cannonballs.pdf"


@pytest.fixture
def agent(monkeypatch):
    real_run = subprocess.run
    calls = []
    renders = []
    state = {"mode": "valid"}

    def fake_run(command, **kwargs):
        if command[0] == "pdftoppm" and "-v" not in command:
            renders.append(command)
            state["renders"] = str(len(renders))
        if command[0] != "codex":
            assert command[0] in ("pdfinfo", "pdftoppm")
            return real_run(command, **kwargs)
        if command[1:] == ["--version"]:
            return subprocess.CompletedProcess(command, 0, "offline-test-agent", "")
        calls.append(command)
        prompt = kwargs["input"]
        state["last_prompt"] = prompt
        match = re.search(r"pages (\[[\d, ]+\])", prompt)
        assert match is not None
        pages = json.loads(match[1])
        images = [command[i + 1] for i, value in enumerate(command) if value == "--image"]
        assert len(images) == len(pages)
        assert all(Path(image).read_bytes().startswith(b"\x89PNG") for image in images)
        output = Path(command[command.index("--output-last-message") + 1])
        if state["mode"] == "missing":
            return subprocess.CompletedProcess(command, 0, "", "")
        result = {
            "pages": [
                {
                    "page": page,
                    "assessment": "Visible material inspected; proof remains unverified.",
                    "findings": [
                        {
                            "severity": "note",
                            "location": "caption",
                            "evidence": "Test finding",
                            "action": "Check caption",
                        }
                    ],
                }
                for page in pages
            ]
        }
        if state["mode"] == "wrong":
            result["pages"][0]["page"] = 999
        elif state["mode"] == "partial":
            result["pages"].pop()
        output.write_text("not json" if state["mode"] == "invalid" else json.dumps(result))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls, state


@pytest.fixture
def invoke(monkeypatch, tmp_path, agent):
    if not all(shutil.which(tool) for tool in ("pdfinfo", "pdftoppm")):
        pytest.skip("Poppler is required for the real PDF integration test")

    def call(*extra, pdfs=(PDF,)):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "review_pages.py",
                "--model",
                "offline-cli",
                *map(str, pdfs),
                "--out",
                str(tmp_path),
                "--pages",
                "1,3",
                *extra,
            ],
        )
        code = review_pages.main()
        return (
            code,
            json.loads((tmp_path / "report.json").read_text()),
            (tmp_path / "summary.md").read_text(),
        )

    return call


def test_parallel_coverage_cache_and_model_invalidation(invoke, agent):
    calls, _ = agent
    code, report, summary = invoke("--jobs", "3", "--batch-size", "1")
    assert code == 0 and report["complete"]
    document = report["documents"][0]
    assert (document["pdf"], document["total_pages"], document["selected_pages"]) == (
        str(PDF),
        len(PdfReader(PDF).pages),
        [1, 3],
    )
    assert [(r["reviewer"], r["pages"]) for r in report["reviews"]] == [
        (reviewer, [page]) for reviewer in ("math", "typography", "typst") for page in (1, 3)
    ]
    assert len(calls) == 6
    assert summary.count("Test finding") == 6
    code, cached, cached_summary = invoke("--jobs", "1", "--batch-size", "1")
    assert code == 0 and cached["complete"] and len(calls) == 6
    assert all(row["status"] == "cached" for row in cached["reviews"])
    assert cached_summary.replace(": cached", ": reviewed") == summary
    invoke("--model", "offline-other", "--batch-size", "1")
    assert len(calls) == 12


@pytest.mark.parametrize("mode", ["wrong", "partial", "invalid", "missing"])
def test_bad_results_never_claim_coverage_and_are_retried(invoke, agent, mode):
    calls, state = agent
    state["mode"] = mode
    code, report, summary = invoke()
    assert code == 1 and not report["complete"]
    assert len(calls) == 6
    assert all(row["status"] == "failed" for row in report["reviews"])
    assert "Complete selected coverage: False" in summary
    state["mode"] = "valid"
    code, report, _ = invoke()
    assert code == 0 and report["complete"] and len(calls) == 9


def test_dry_run_never_reviews_or_claims_completion(invoke, agent):
    calls, _ = agent
    code, report, summary = invoke("--dry-run")
    assert code == 0 and not report["complete"]
    assert not calls
    assert len(report["reviews"]) == 3
    assert all(row["status"] == "planned" for row in report["reviews"])
    assert "Dry run: True" in summary


@pytest.mark.parametrize("spec", ["0", "25", "3-1", "1,", "1.5"])
def test_invalid_page_selection(spec):
    with pytest.raises(ValueError):
        review_pages.select_pages(spec, 24)


def test_page_selection_deduplicates_and_sorts():
    assert review_pages.select_pages("3,1-3,5", 24) == [1, 2, 3, 5]
    assert review_pages.select_pages(None, 3) == [1, 2, 3]


def test_corrupt_cached_result_is_reviewed_again(invoke, agent, tmp_path):
    calls, _ = agent
    _, report, _ = invoke()
    cache = tmp_path / "cache" / f"{report['reviews'][0]['cache_key']}.json"
    cache.write_text(json.dumps({"pages": []}))
    code, report, _ = invoke()
    assert code == 0 and report["complete"]
    assert len(calls) == 4
    assert [row["status"] for row in report["reviews"]] == ["reviewed", "cached", "cached"]


@pytest.mark.parametrize("page", [True, 1.0, "1"])
def test_review_page_numbers_require_integers(page):
    with pytest.raises(ValueError, match="page number"):
        review_pages.validate(
            {"pages": [{"page": page, "assessment": "Inspected", "findings": []}]}, [1]
        )


def test_duplicate_reviewed_pages_do_not_cover_missing_page():
    with pytest.raises(ValueError, match="duplicate"):
        review_pages.validate(
            {"pages": [{"page": 1, "assessment": "Inspected", "findings": []}] * 2}, [1, 3]
        )


def test_viewer_override_changes_render_prompt_and_cache(invoke, agent):
    calls, state = agent
    keys = []
    for mode, viewport, phrase in [
        ("phone", (375, 760), "Phone portrait"),
        ("desktop", (1280, 800), "Desktop viewport"),
    ]:
        code, report, summary = invoke("--viewer", mode)
        assert code == 0 and report["complete"]
        assert report["documents"][0]["viewer"]["mode"] == mode
        assert all(row["viewer"]["mode"] == mode for row in report["reviews"])
        assert phrase in state["last_prompt"]
        assert mode in summary
        keys.append({row["cache_key"] for row in report["reviews"]})
        for command in calls[-3:]:
            for index, flag in enumerate(command):
                if flag == "--image":
                    width, height = struct.unpack(
                        ">II", Path(command[index + 1]).read_bytes()[16:24]
                    )
                    assert width <= viewport[0] and height <= viewport[1]
                    assert width / height == pytest.approx(612 / 792, abs=0.003)
        assert report["documents"][0]["page_dimensions"]["1"] == {
            "width_pt": 612.0,
            "height_pt": 792.0,
            "rotation": 0,
        }
    assert keys[0].isdisjoint(keys[1]) and len(calls) == 6


def test_mixed_pdf_auto_viewers(invoke, agent):
    calls, _ = agent
    phone = PDF.with_name("cannonballs-phone.pdf")
    code, report, summary = invoke(pdfs=(PDF, phone))
    assert code == 0 and report["complete"]
    assert [(doc["viewer"]["mode"], doc["total_pages"]) for doc in report["documents"]] == [
        ("desktop", len(PdfReader(PDF).pages)),
        ("phone", len(PdfReader(phone).pages)),
    ]
    assert len(calls) == 6 and len(report["reviews"]) == 6
    for doc in report["documents"]:
        assert f"selected [1, 3] of {doc['total_pages']} pages" in summary


def write_two_page_pdf(path, second_width, rotation=0):
    """Two vector rectangles; alter only page two's painted width."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>",
    ]
    for index, width in [(3, 100), (5, second_width)]:
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate {rotation} /Resources << >> /Contents {index + 1} 0 R >>".encode()
        )
        stream = f"0 0 0 rg 50 50 {width} 100 re f\n".encode()
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"endstream")
    data = b"%PDF-1.4\n"
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    start = len(data)
    data += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:])
    data += f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    path.write_bytes(data)


def test_render_cache_and_single_changed_page(invoke, agent, tmp_path):
    calls, state = agent
    pdf = tmp_path / "two.pdf"
    write_two_page_pdf(pdf, 150)
    options = ("--pages", "1-2", "--batch-size", "1")
    code, report, _ = invoke(*options, pdfs=(pdf,))
    assert code == 0 and len(calls) == 6 and state["renders"] == "2"
    code, repeated, _ = invoke(*options, pdfs=(pdf,))
    assert code == 0 and len(calls) == 6 and state["renders"] == "2"
    assert [r["cache_key"] for r in report["reviews"]] == [
        r["cache_key"] for r in repeated["reviews"]
    ]
    image = Path(calls[0][calls[0].index("--image") + 1])
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    code, repaired, _ = invoke(*options, pdfs=(pdf,))
    assert code == 0 and len(calls) == 6 and state["renders"] == "3"
    assert len(image.read_bytes()) > 8
    write_two_page_pdf(pdf, 250)
    code, changed, _ = invoke(*options, pdfs=(pdf,))
    assert code == 0 and changed["complete"] and len(calls) == 9
    assert [(r["pages"], r["status"]) for r in changed["reviews"]] == [
        ([page], status) for _ in range(3) for page, status in [(1, "cached"), (2, "reviewed")]
    ]


@pytest.mark.parametrize("rotation", [90, 270])
def test_rotated_pages_fit_viewport_without_distortion(invoke, agent, tmp_path, rotation):
    calls, _ = agent
    pdf = tmp_path / "rotated.pdf"
    write_two_page_pdf(pdf, 150, rotation)
    code, report, _ = invoke("--pages", "1", "--viewer", "phone", pdfs=(pdf,))
    assert code == 0
    assert report["documents"][0]["page_dimensions"]["1"] == {
        "width_pt": 792.0,
        "height_pt": 612.0,
        "rotation": rotation,
    }
    image = Path(calls[0][calls[0].index("--image") + 1])
    width, height = struct.unpack(">II", image.read_bytes()[16:24])
    assert width <= 375 and height <= 760
    assert width / height == pytest.approx(792 / 612, abs=0.005)


def test_swapped_valid_png_is_rendered_again(invoke, agent, tmp_path):
    calls, stats = agent
    _, result, _ = invoke()
    images = result["documents"][0]["images"]
    first = Path(images["1"]["path"])
    original = first.read_bytes()
    first.write_bytes(Path(images["3"]["path"]).read_bytes())
    assert original != first.read_bytes() and review_pages.valid_png(first)
    _, repeated, _ = invoke()
    assert first.read_bytes() == original and stats["renders"] == "3"
    assert repeated["work"]["reused"] == 6 and len(calls) == 3

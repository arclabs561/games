"""Adaptive batches bound image work while preserving per-role page coverage."""

import json
import struct
from collections import Counter
from pathlib import Path

import pytest

from tests.test_review_pages import agent as agent
from tests.test_review_pages import invoke as invoke


def write_pages(path, changed=False, desktop=False):
    width, height = (1800, 800) if desktop else (316.8, 547.2)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 5 0 R 7 0 R 9 0 R 11 0 R 13 0 R] /Count 6 >>",
    ]
    for page in range(1, 7):
        index = 2 * page + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] /Resources << >> /Contents {index + 1} 0 R >>".encode()
        )
        rectangle_width = 150 if changed and page == 2 else 70 + page * 5
        stream = f"0 0 0 rg 30 30 {rectangle_width} 100 re f\n".encode()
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


def assert_coverage(report):
    covered = Counter(
        (row["reviewer"], page["page"])
        for row in report["reviews"]
        for page in row.get("result", {}).get("pages", [])
    )
    assert covered == Counter(
        {(role, page): 1 for role in ("math", "typography", "typst") for page in range(1, 7)}
    )


def images(command):
    return [Path(command[index + 1]) for index, value in enumerate(command) if value == "--image"]


def test_phone_batches_reuse_unchanged_units(invoke, agent, tmp_path):
    calls, _ = agent
    pdf = tmp_path / "six-phone.pdf"
    write_pages(pdf)
    options = ("--pages", "1-6", "--jobs", "1")
    code, report, _ = invoke(*options, pdfs=(pdf,))
    assert code == 0 and report["complete"]
    assert_coverage(report)
    assert [len(images(call)) for call in calls] == [6, 6, 6]
    assert report["work"] == {"calls": 3, "images": 18, "reused": 0, "mode": "auto"}
    invoke(*options, pdfs=(pdf,))
    assert len(calls) == 3
    write_pages(pdf, changed=True)
    code, report, _ = invoke(*options, pdfs=(pdf,))
    assert code == 0 and report["complete"]
    assert_coverage(report)
    assert [[int(path.stem) for path in images(call)] for call in calls[3:]] == [
        [1, 2],
        [2],
        [1, 2],
    ]
    assert report["work"] == {"calls": 3, "images": 5, "reused": 13, "mode": "auto"}
    _, report, _ = invoke(*options, pdfs=(pdf,))
    assert len(calls) == 6
    assert report["work"] == {"calls": 0, "images": 0, "reused": 18, "mode": "auto"}


def test_desktop_packing_respects_count_and_pixel_budget(invoke, agent, tmp_path):
    calls, _ = agent
    pdf = tmp_path / "six-desktop.pdf"
    write_pages(pdf, desktop=True)
    code, report, _ = invoke("--pages", "1-6", pdfs=(pdf,))
    assert code == 0
    assert_coverage(report)
    assert len(calls) == 9
    for call in calls:
        files = images(call)
        assert len(files) == 2
        sizes = [struct.unpack(">II", file.read_bytes()[16:24]) for file in files]
        assert sum(width * height for width, height in sizes) <= 1_600_000


def test_explicit_one_page_batches_remain_fixed(invoke, agent, tmp_path):
    calls, _ = agent
    pdf = tmp_path / "six-phone.pdf"
    write_pages(pdf)
    _, report, _ = invoke("--pages", "1-6", "--batch-size", "1", pdfs=(pdf,))
    assert_coverage(report)
    assert len(calls) == 18 and all(len(images(call)) == 1 for call in calls)
    assert report["work"]["mode"] == "fixed"


def test_dry_run_plans_without_paid_calls(invoke, agent, tmp_path):
    calls, _ = agent
    pdf = tmp_path / "six-phone.pdf"
    write_pages(pdf)
    code, report, _ = invoke("--pages", "1-6", "--dry-run", pdfs=(pdf,))
    assert code == 0 and not report["complete"] and not calls
    assert report["work"]["calls"] == report["work"]["images"] == 0
    assert all(row["status"] == "planned" for row in report["reviews"])


def test_one_shot_history_first_report_and_repeat(invoke, agent, tmp_path):
    calls, _ = agent
    pdf = tmp_path / "six-phone.pdf"
    write_pages(pdf)
    history = tmp_path / "history"
    options = (
        "--pages",
        "1-6",
        "--model",
        "offline",
        "--history",
        str(history),
        "--goal",
        "read the diagrams",
    )
    assert invoke(*options, pdfs=(pdf,))[0] == 0
    before = json.loads((history / "history.json").read_text())
    assert before["era"] == 1 and before["events"][0]["decision"] == "START"
    assert invoke(*options, pdfs=(pdf,))[0] == 0
    assert json.loads((history / "history.json").read_text()) == before
    assert len(calls) == 3


@pytest.mark.parametrize("change", ["model", "truncated-cache"])
def test_cache_invalidation_preserves_exact_role_coverage(invoke, agent, tmp_path, change):
    calls, _ = agent
    pdf = tmp_path / "six-phone.pdf"
    write_pages(pdf)
    options = ("--pages", "1-6")
    _, report, _ = invoke(*options, pdfs=(pdf,))
    if change == "model":
        extra = ("--model", "another-offline-model")
    else:
        cache = tmp_path / "cache" / f"{report['reviews'][0]['cache_key']}.json"
        cache.write_text('{"pages":')
        extra = ()
    code, report, _ = invoke(*options, *extra, pdfs=(pdf,))
    assert code == 0 and report["complete"]
    assert_coverage(report)
    assert len(calls) == (6 if change == "model" else 4)
    assert report["work"]["calls"] == (3 if change == "model" else 1)


def test_unselected_pair_partner_does_not_enter_review_or_cache(invoke, agent, tmp_path):
    calls, _ = agent
    pdf = tmp_path / "six-phone.pdf"
    write_pages(pdf)
    invoke("--pages", "2,3", "--jobs", "1", pdfs=(pdf,))
    assert [[int(path.stem) for path in images(call)] for call in calls] == [[2, 3]] * 3
    write_pages(pdf, changed=True)
    _, report, _ = invoke("--pages", "2,3", "--jobs", "1", pdfs=(pdf,))
    assert [[int(path.stem) for path in images(call)] for call in calls[3:]] == [[2]] * 3
    covered = Counter(
        (row["reviewer"], page["page"])
        for row in report["reviews"]
        for page in row["result"]["pages"]
    )
    assert covered == Counter(
        {(role, page): 1 for role in ("math", "typography", "typst") for page in (2, 3)}
    )


def test_failed_batch_retries_count_actual_image_work(invoke, agent, tmp_path):
    calls, state = agent
    state["mode"] = "invalid"
    pdf = tmp_path / "six-phone.pdf"
    write_pages(pdf)
    code, report, _ = invoke("--pages", "1-6", pdfs=(pdf,))
    assert code == 1 and not report["complete"]
    assert len(calls) == 6
    assert report["work"] == {"mode": "auto", "calls": 6, "images": 36, "reused": 0}


def test_stopped_history_blocks_model_calls_on_changed_pages(invoke, agent, tmp_path, monkeypatch):
    from tools import review_history

    history = tmp_path / "history"
    pdf = tmp_path / "six-phone.pdf"
    options = ("--pages", "1-6", "--history", str(history), "--goal", "Track the rectangle")
    calls, _ = agent
    write_pages(pdf)
    invoke(*options, pdfs=(pdf,))
    baseline = (tmp_path / "report.json").read_bytes()
    assert len(calls) == 3

    def uncertain(*args):
        return {
            "era": "uncertain",
            "evidence": "No change in purpose established",
            "preserve": "Spacing",
        }

    monkeypatch.setattr(review_history, "classify", uncertain)
    write_pages(pdf, changed=True)
    invoke(*options, pdfs=(pdf,))
    assert json.loads((history / "history.json").read_text())["closed"]
    pdf.write_bytes(pdf.read_bytes().replace(b" 150 100 re", b" 180 100 re"))
    invoke(*options, pdfs=(pdf,))
    assert len(calls) == 3 and (tmp_path / "report.json").read_bytes() == baseline

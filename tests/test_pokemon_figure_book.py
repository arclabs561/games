"""Check the shared numerical inputs, drawing and paper connections."""

import base64
import json
import os
import re
from pathlib import Path
from xml.etree import ElementTree

import pytest

from pokemon import figure_book, reader, scale_choices, scale_review, scale_tree
from pokemon.figure_model import Panel, Row


def test_scales_cannot_hide_observations():
    for row in (
        Row("A", 0, "0"),
        Row("A", 12, "12", dots=[21]),
        Row("B", 12, "12", interval=(4, 1)),
    ):
        with pytest.raises(ValueError):
            Panel("Cropped", [row], 10, 20)
    with pytest.raises(ValueError, match="baseline"):
        Panel("Partial bar", [Row("B", 15, "15")], 10, 20)


def check_outputs(out, sheets):
    charts, files = figure_book.render(out, sheets)
    figure_book.verify_links(out, files)
    for absent in files:
        with pytest.raises(ValueError, match="Missing figure download"):
            figure_book.verify_links(out, [path for path in files if path != absent])
    assert len(charts) == len(sheets)
    for s in sheets:
        html = charts[s["id"]]["html"]
        artist = html.split("base64,", 1)[1].split('"', 1)[0]
        svg = ElementTree.fromstring(base64.b64decode(artist, validate=True))
        assert svg.tag == "{http://www.w3.org/2000/svg}svg"
        assert float(svg.attrib["viewBox"].split()[2]) == 272
        assert s["id"] + ".svg" in html
    assert json.loads(files[2].read_text()) == json.loads(json.dumps(sheets))
    for f in files[:2]:
        body = f.read_bytes()
        assert body.startswith(b"%PDF-")
        assert len(re.findall(rb"/Type\s*/Page\b", body)) == len(sheets)
    return charts


def test_portable_figures_use_recorded_outcomes(tmp_path):
    sheets = figure_book.collect()
    assert [s["id"] for s in sheets] == [f"H{i}" for i in range(1, 8)]
    pairs = sheets[1]["panels"][0]["rows"]
    assert [r["value"] for r in pairs] == pytest.approx(
        [100 * n / 280 for n in (171, 192, 189, 204)]
    )
    assert [r["start"] for r in pairs] == pytest.approx(
        [100 * n / 280 for n in (179, 185, 183, 201)]
    )
    counts = sheets[3]["panels"][0]["rows"]
    assert [r["value"] for r in counts] == [23, 13, 51, 9]
    check_outputs(tmp_path, sheets)


@pytest.mark.skipif(not os.getenv("P11_ARCHIVE"), reason="Private selection archive")
def test_every_figure_draws_with_the_same_checkpoint(tmp_path):
    base = Path(os.environ["P11_ARCHIVE"])
    run = base / "scale-run"
    out = base / "plot-review"
    step = 20000
    sheets = figure_book.collect(
        out,
        scale_review.recent(run, step),
        scale_tree.read_winners(run, step),
        scale_choices.dataset(base, step),
    )
    charts = check_outputs(tmp_path, sheets)
    assert len(charts) == 28
    assert "216 → 237" in charts["T3"]["html"]
    assert "2,986" in charts["S6"]["html"]
    archive = (figure_book.HERE / "review_gallery.html").read_text()
    ids = re.findall(r"^\['([A-Z]\d+)',", archive, re.M)
    assert len(ids) == len(charts) and set(ids) == set(charts)


def test_experiment_groups_round_trip_without_adding_studies_to_the_paper():
    available = reader.ALL | {"studies", "index"}
    manuscript = (figure_book.HERE / "pokemon.typ").read_text()
    toc = reader.contents(available)
    for group, entries in reader.SECTIONS:
        title = reader.SECTION_TOPICS[group]
        assert title in manuscript
        anchor = reader.topic_anchor(group)
        assert f'id="{anchor}"' in toc
        for slug, _ in entries:
            page = reader.frame("<main></main>", slug, available)
            assert f"index.html#paper-{anchor}" in page
            assert f"studies.html#{anchor}" in page

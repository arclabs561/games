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
    assert [s["id"] for s in sheets] == [f"H{i}" for i in range(1, 8)] + [
        f"D{i}" for i in range(1, 5)
    ]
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
    assert len(charts) == 32
    assert "216 → 237" in charts["T3"]["html"]
    assert "2,986" in charts["S6"]["html"]
    panels = {s["id"]: s["panels"] for s in sheets}
    opening = panels["S5"][0]["rows"]
    counts = [int(row["text"].split(" / ")[0].replace(",", "")) for row in opening]
    assert counts == sorted(counts, reverse=True)
    assert [row["value"] for row in opening] == pytest.approx([100 * n / 40_000 for n in counts])
    example, pooled = panels["S9"]
    assert "Latios (Leftovers)" in example["heading"]
    assert example["cells"] == [
        ["Prediction", "Latios · Shell Bell", "5 / 15"],
        ["Random", "Registeel · no item", "0 / 15"],
    ]
    assert pooled["rows"][0]["value"] == pytest.approx(100 * (301_677 - 300_414) / (15 * 21_179))
    assert "20 of 20 runs" in charts["S9"]["html"]
    assert "−0.002" in charts["S9"]["html"] or "-0.002" in charts["S9"]["html"]
    archive = (figure_book.HERE / "review_gallery.html").read_text()
    ids = re.findall(r"^\['([A-Z]\d+)',", archive, re.M)
    assert set(ids) == {k for k in charts if not k.startswith("D")}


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


def test_exploratory_identity_counts_and_player_reversals():
    from pokemon import winner_identity as identity

    data = identity.load()
    basic, extra = identity.summarize(data)
    assert basic["overlap"] == [22, 10, 0, 0]
    assert extra["overlap"] == [79, 13, 0, 0]
    for result in (basic, extra):
        assert result["pairs"] == 190
        assert sum(row[0] == 1 for row in result["counts"]) == 19
        for counts, unordered in zip(result["counts"], result["unordered"], strict=True):
            assert counts == sorted(counts)
            assert counts[0] <= unordered <= counts[2] <= 100
    assert [a["edits"]["comparisons"] for a in (basic, extra)] == [1691, 1886]
    assert [a["edits"]["evs"] for a in (basic, extra)] == [1229, 382]
    figures = identity.figures(data)
    assert [p.rows[2].value for p in figures["D1"].panels] == [66, 40]
    assert "20 to 87" in figures["D1"].caption
    assert [(r.start, r.value) for r in figures["D4"].panels[0].rows] == [
        (1, 0),
        (0, 0),
        (-2, 4),
        (-7, 3),
        (0, 0),
    ]
    row = data["runs"][0][0][0]
    a, b, c, program = row
    same = identity.identities(data, row)
    swapped = identity.identities(data, [a, c, b, program])
    assert same[0] == swapped[0] and same[1] != swapped[1]
    assert same[:3] == identity.identities(data, [a, b, c, (program + 1) % 5])[:3]
    with pytest.raises(ValueError):
        identity.identities(data, [a, b, -1, program])

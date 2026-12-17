"""The offline edition should contain the checked results and resolve its own reading links."""

import json
import re
import subprocess
from html import escape

import numpy as np
import pytest

from tools.read_notebooks import ROOT, STUDIES, build, output_html


@pytest.fixture(scope="module")
def edition():
    return build()


def test_clauncher_diagram_matches_the_saved_maps():
    from maps import data, som, study

    text = (ROOT / "docs/notebooks.typ").read_text()
    diagram = text.split("#let neighbors = (")[1].split("\n)")[0]
    rows = re.findall(r'\("([A-Za-z]+)", ([-.\d]+), ([-.\d]+), (\d+)\)', diagram)
    names, stats, _ = data.pokemon()
    i = names.index("Clauncher")
    distances = ((stats - stats[i]) ** 2).sum(axis=1)
    assert len(names) == 705
    assert {names[j] for j in np.flatnonzero((distances > 0) & (distances <= 136))} == {
        "Squirtle",
        "Chikorita",
    }
    points = study.stored_maps()["pokemon/t-SNE"]
    delta = points - points[i]
    order = np.argsort((delta**2).sum(axis=1))[1:6]
    assert rows == [
        (names[j], f"{delta[j, 0]:.3f}", f"{delta[j, 1]:.3f}", str(int(distances[j])))
        for j in order
    ]

    model, x = study.pokemon_map()
    squares = som.positions(model, x)
    assert np.array_equal(squares[i], squares[names.index("Swirlix")])
    for name in ("Squirtle", "Chikorita"):
        assert np.linalg.norm(squares[i] - squares[names.index(name)]) == 1


def test_every_tracked_notebook_and_its_saved_figures(edition):
    tracked = subprocess.check_output(["git", "ls-files", "*.ipynb"], cwd=ROOT, text=True)
    assert sorted(s.path for s in STUDIES) == sorted(tracked.splitlines())
    for study in STUDIES:
        chapter = edition.split(f'<article id="{study.slug}">')[1].split("</article>")[0]
        cells = json.loads((ROOT / study.path).read_text())["cells"]
        assert chapter.count("<details>") == sum(c["cell_type"] == "code" for c in cells)
        assert "<details open" not in chapter
        for cell in cells:
            if cell["cell_type"] == "code":
                assert f"<code>{escape(''.join(cell['source']))}</code>" in chapter
            for output in cell.get("outputs", []):
                if "image/png" in output.get("data", {}):
                    assert "".join(output["data"]["image/png"]).strip() in chapter
                elif "text" in output:
                    assert escape("".join(output["text"]).rstrip()) in chapter


def test_offline_reading_and_return_links(edition):
    anchors = re.findall(r' id="([^"]+)"', edition)
    assert len(anchors) == len(set(anchors))
    for href in re.findall(r' href="([^"]+)"', edition):
        if not href.startswith(("http://", "https://")):
            assert href.startswith("#") and href[1:] in anchors, href
    assert "<script" not in edition
    assert "data:image/" not in re.sub(r"<img [^>]+>", "", edition)
    assert all(src.startswith("data:image/") for src in re.findall(r' src="([^"]+)"', edition))
    assert "<math " in edition and "$" not in edition
    assert "192,247" in edition and "7811" in edition
    assert "35, 57, 35, 57" in edition
    starters = edition.split('<aside id="pokemon-starters-note">')[1].split("</aside>")[0]
    assert "Strict reversals among 210 pairs" in starters
    assert "<td>infernape</td>" in starters and ">35</td>" in starters
    assert 'href="#pokemon-starters-reference"' in starters
    for note, example in (
        ("boggle-unseen", "PRIMAGES"),
        ("three-players", "1/7,560"),
        ("shelf-distance", "data:image/svg+xml;base64,"),
        ("sne-ties", "the tenth and eleventh neighbors"),
        ("pokemon-usage", "Electric/Flying"),
    ):
        aside = edition.split(f'<aside id="{note}-note">')[1].split("</aside>")[0]
        assert example in aside and f'href="#{note}-reference"' in aside
    assert 'id="som-ties-reference" href="#sne-ties-note"' in edition
    shared = edition.split('<aside id="sne-ties-note">')[1].split("</aside>")[0]
    assert 'href="#som-ties-reference"' in shared
    assert edition.count("<h2>Equal neighbors should survive a change of row order</h2>") == 1
    related = edition.split('<section class="related-notes"')[1]
    assert '<aside id="boggle-note">' in related and '<aside id="pokemon-note">' in related
    pokemon = edition.split('<article id="pokemon">')[1].split("</article>")[0]
    assert '<aside id="pokemon-note">' not in pokemon


def test_only_table_values_survive_a_rich_output():
    html = (
        '<style>body{display:none}</style><table onclick="bad()"><tr><td>1 &lt; 2</td></tr></table>'
    )
    output = output_html({"data": {"text/html": html}}, iter(()))
    assert "<table><tr><td>1 &lt; 2</td></tr></table>" in output
    assert "bad()" not in output and "display:none" not in output
    with pytest.raises(ValueError):
        output_html({"output_type": "error"}, iter(()))

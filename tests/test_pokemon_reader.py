"""Check the published HTML boundary, including both partial refresh paths."""

import json
import shutil
import subprocess

import pytest

from book.catalog import catalog
from book.paper_site import paths
from pokemon import p21_publish, paper_publish, reader
from pokemon.gallery_server import digest, snapshot

PAPER = """<!DOCTYPE html><html><head><title>Pokemon</title></head><body>
<nav><a href="index.html">All games</a><a href="pokemon-phone.pdf">PDF</a></nav>
<h1>A weakness for everything</h1><p class="subtitle">Pokémon</p><p>Introduction</p>
<h2>7. Whole battles are a different experiment</h2><math><mi>x</mi></math>
<span id="lead-advice"></span><h3>7.5. Should your fastest Pokémon go first?</h3>
<p>Preserve this evidence.</p></body></html>"""
STUDY = """<!doctype html><html><style>body{margin:0}</style>
<header><nav><a href="#more">Details</a></nav></header>
<main><h1>Test</h1><details><summary>Go</summary><p id="more">Answer</p></details>
<script type="application/json" id="data">{"a":123}</script></main></html>"""
PICTURES = {k: "data:image/png;base64,AA==" for k in ("Milotic", "Donphan", "Swampert")}


def test_paper_matches_type_chart_and_preserves_original_math():
    data = reader.data(PICTURES)
    assert data["rows"]["Electric"] == [2, 0, 0]
    assert data["rows"]["Ice"] == [0.5, 2, 1]
    assert data["rows"]["Grass"] == [2, 2, 4]
    page = reader.paper_page(PAPER, data, {"index", "studies", "plots"})
    assert 'href="plots.html#leadAdvice"' in page
    assert 'id="lead-advice"' in page and 'href="#section-7-5"' in page
    assert 'href="papers/pokemon-phone.pdf"' in page
    assert 'href="papers/index.html"' in page
    assert "<math><mi>x</mi></math>" in page
    assert page.count("Preserve this evidence.") == 1
    assert "optimizer.html" not in page
    assert "location.replace" not in page and "validation.html" not in page
    assert page.index("Introduction") < page.index('id="chart-example"') < page.index("<h2")


def test_private_reader_keeps_deep_links_and_data(tmp_path):
    base = tmp_path.resolve()
    out = base / "plot-review"
    for slug in reader.ALL:
        page = (base if "/" in slug else out) / reader.path(slug)
        page.parent.mkdir(exist_ok=True, parents=True)
        page.write_text(STUDY)
    paper = out / "papers/pokemon.html"
    paper.parent.mkdir()
    paper.write_text(PAPER)
    files = list(base.rglob("*.html"))
    reader.finish(out, files, PICTURES)
    index = (out / "index.html").read_text()
    assert "location.replace" in index and "validation" in index
    listing = (out / "studies.html").read_text()
    assert len(reader.ALL) == sum(len(items) for _, items in reader.SECTIONS)
    for slug in reader.ALL:
        assert f'href="{reader.path(slug)}"' in listing
    for file in files:
        if file.suffix != ".html" or file == paper:
            continue
        html = file.read_text()
        assert html.count('id="reader-nav"') == 1 and html.count('id="reader-style"') == 1
        assert reader.frame(html, "plots", set()) == html
        if file.stem not in {"index", "studies"}:
            assert '{"a":123}' in html
            assert 'class="reader-jumps"' in html
    assert 'href="../studies.html"' in (base / "coverage/variables.html").read_text()


def test_partial_paper_and_training_publications_keep_navigation(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    out = base / "plot-review"
    out.mkdir()
    store = base / "store"
    store.mkdir()
    (store / "source-path").write_text(str(base))
    site = base / "site"
    site.mkdir()
    for name in paths(catalog()):
        (site / name).write_bytes(b"%PDF-1.6" if name.endswith(".pdf") else PAPER.encode())
    files = [out / n for n in ("training.html", "p18.html", "plots.html", "validation.html")]
    for f in files:
        f.write_text(STUDY)
    reader.finish(out, files, PICTURES)
    receipt = out / "source.json"
    receipt.write_text(
        json.dumps(dict(outputs={str(f.relative_to(base)): digest(f.read_bytes()) for f in files}))
    )
    paper_publish.publish(base, site, store)
    assert 'id="chart-example"' in (out / "index.html").read_text()
    monkeypatch.setattr(p21_publish, "render", lambda *_: ("{}", STUDY))
    monkeypatch.setattr(p21_publish.p18_results, "render", lambda *_: ({}, STUDY))
    monkeypatch.setattr(p21_publish.gallery_login, "sync", lambda _: True)
    p21_publish.publish(
        base, base, dict(status="test", games=2, samples=2, teams=[], checkpoints=[])
    )
    outputs = snapshot(base, receipt.read_bytes())[1]
    for page in ("index.html", "training.html", "p18.html"):
        assert b'id="reader-nav"' in outputs[page][1]


@pytest.mark.skipif(not shutil.which("node"), reason="Browser script requires Node")
def test_previous_bookmarks_work_on_load_and_after_reading_the_paper():
    program = reader.LEGACY.removeprefix("<script>").removesuffix("</script>")
    before = """
    const location={hash:'#M1',replace:dest=>console.log(dest)};
    const document={getElementById:id=>id==='lead-advice'};
    let listener;
    const addEventListener=(key,fn)=>{if(key==='hashchange')listener=fn};
    """
    after = """
    for(const hash of ['#lead-advice','#losses','','#S1']){
        location.hash=hash;listener();
    }
    """
    actual = subprocess.check_output(["node", "-e", before + program + after], text=True)
    assert actual.splitlines() == ["plots.html#M1", "validation.html#losses", "plots.html#S1"]

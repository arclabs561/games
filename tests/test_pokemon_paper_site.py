import json

import pytest

from book.catalog import catalog, source
from book.paper_site import package, paths
from pokemon.gallery_server import digest, snapshot
from pokemon.paper_publish import publish


def test_typed_editions_and_mirror(tmp_path):
    site = tmp_path / "site"
    stage = tmp_path / "build"
    entries = catalog()
    for r in entries:
        doc = source(stage, r.slug)
        doc.parent.mkdir(parents=True, exist_ok=True)
        doc.with_suffix(".html").write_text(
            "<!DOCTYPE html><html><head></head><body>text</body></html>"
        )
        for suffix in (".pdf", "-phone.pdf"):
            doc.with_name(r.slug + suffix).write_bytes(b"%PDF-1.6")
    package(stage, site, entries)
    assert {p.name for p in site.iterdir()} == set(paths(entries))
    assert 'href="pokemon-phone.pdf"' in (site / "pokemon.html").read_text()
    from html import escape

    index = (site / "index.html").read_text()
    for row in entries:
        assert escape(row.condition) in index
    # A corrupt final edition must leave the entire previous reader intact.
    previous = {p.name: p.read_bytes() for p in site.iterdir()}
    last = source(stage, entries[-1].slug)
    last.with_suffix(".pdf").write_bytes(b"corrupt")
    source(stage, entries[0].slug).with_suffix(".html").write_text(
        "<html><head></head><body>changed first paper</body></html>"
    )
    with pytest.raises(ValueError, match="Unexpected edition"):
        package(stage, site, entries)
    assert {p.name: p.read_bytes() for p in site.iterdir()} == previous
    base = tmp_path.resolve() / "base"
    out = base / "plot-review"
    out.mkdir(parents=True)
    store = tmp_path / "mirror"
    store.mkdir()
    (store / "source-path").write_text(str(base))
    (out / "index.html").write_bytes(b"gallery")
    receipt = out / "source.json"
    receipt.write_text(json.dumps(dict(outputs={"plot-review/index.html": digest(b"gallery")})))
    publish(base, site, store)
    _, files = snapshot(base, receipt.read_bytes())
    assert files["papers/pokemon-phone.pdf"][:2] == ("application/pdf", b"%PDF-1.6")
    assert files["index.html"][1].startswith(b"gallery")
    assert files["papers/index.html"][0] == "text/html"
    for bad in [
        "plot-review/papers/../secret.pdf",
        "plot-review/papers/private.js",
        "plot-review/papers/sub/other.pdf",
    ]:
        with pytest.raises(ValueError):
            snapshot(base, json.dumps(dict(outputs={bad: "bad"})).encode())


def test_just_html_flag(monkeypatch):
    from book import catalog as c

    calls = []
    monkeypatch.setattr(c.subprocess, "run", lambda args, **kwargs: calls.append(args))
    c.rebuild([r for r in c.catalog() if r.slug == "pokemon"], booklets=False, html_only=True)
    assert len(calls) == 1 and calls[0][-2:] == ["pokemon/pokemon.typ", "--html-only"]

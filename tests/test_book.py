"""A plausible link to another game must fail even when the target exists."""

import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest
from pypdf import PdfReader
from pypdf.generic import DecodedStreamObject, NameObject

from book.catalog import DOWNLOADS, ROOT, catalog, check_cases, collect, editions, validate
from book.verify import verify_opening_piles


def test_standalone_maps_spreads_have_the_same_art_and_hide_the_solution(tmp_path):
    subprocess.run(
        ["uv", "run", "--locked", "book/build.py", "--chapter", "maps", "--out", str(tmp_path)],
        cwd=ROOT,
        check=True,
    )
    left = PdfReader(tmp_path / "maps-chapter-Desktop.pdf")
    single = PdfReader(tmp_path / "maps-chapter-Phone.pdf")
    assert 2 * len(left.pages) == len(single.pages)
    for i, p in enumerate(single.pages):
        spread = left.pages[i // 2]
        assert float(spread.mediabox.width) == pytest.approx(2 * float(p.mediabox.width))

        def body(page, column):
            return page["/Resources"]["/XObject"][f"/P{column}"].get_data()

        assert body(spread, i % 2) == body(p, 0)
    for pdf in [left, single]:
        pages = [page.extract_text() for page in pdf.pages]
        assert "Sorting a bookcase" in pages[0]
        assert any("Which gray is brighter?" in t for t in pages)
        question = next(i for i, t in enumerate(pages) if "Four books and six pairs" in t)
        answer = next(i for i, t in enumerate(pages) if "All six answers reverse" in t)
        assert answer == question + 1
        assert all(
            "games.invalid" not in str(ref.get_object())
            for p in pdf.pages
            for ref in (p.annotations or [])
        )


@pytest.mark.pdf
@pytest.mark.parametrize("suffix", ["", "-phone"])
def test_first_pile_is_visible_with_the_example_even_if_caption_survives(suffix):
    path = ROOT / "cannonballs" / f"cannonballs{suffix}.pdf"
    page = PdfReader(path).pages[0]
    verify_opening_piles(page)
    stream = page.get_contents()
    assert stream is not None
    hidden = DecodedStreamObject()
    hidden.set_data(stream.get_data().replace(b"h\nB\nQ", b"h\nn\nQ"))
    page[NameObject("/Contents")] = hidden
    assert "A square pile of four layers" in page.extract_text()
    with pytest.raises(ValueError, match="both piles immediately"):
        verify_opening_piles(page)


@pytest.mark.pdf
def test_maps_desktop_keeps_the_measurement_beside_the_figure():
    pages = PdfReader(ROOT / "maps/maps.pdf").pages
    texts = [" ".join(page.extract_text().split()) for page in pages]
    photos = next(i for i, text in enumerate(texts) if "Four spines from the first draw" in text)
    assert len(pages[photos].images) >= 4
    assert "Palette by area" in texts[photos]
    chart = next(t for t in texts if "42 colors shown" in t)
    for phrase in ("15 colors shown", "78 colors shown", "Books filed here", "Midnight blue"):
        assert phrase in chart
    comparison = next(t for t in texts if "Closest to indigo" in t)
    assert "Same as Oklab" in comparison and "78/139" in comparison


def test_every_study_has_two_standalone_editions_and_a_chapter():
    rows = catalog()
    assert len(rows) == 18
    for row in rows:
        readme = (ROOT / row.slug / "README.md").read_text()
        for ending in [".pdf", "-phone.pdf"]:
            assert f"({DOWNLOADS}/{row.slug}{ending})" in readme
    credits = (ROOT / "book/voices.typ").read_text()
    assert re.findall(r'^#note\("([^"]+)"', credits, re.M) == [row.name for row in rows]


def test_pages_link_only_to_published_pdfs():
    """A release holds the catalog's editions. A link to any other file, or to a PDF in the
    checkout, would break for a reader on GitHub."""
    published = {pdf.name for pdf in editions(catalog())}
    linked = set()
    for page in [ROOT / "README.md", *ROOT.glob("*/*.md"), *ROOT.glob("*/*.ipynb")]:
        text = page.read_text()
        assert not re.findall(r"\]\((?!https?:)[^)\s]+\.pdf\)", text), page
        linked |= set(re.findall(re.escape(DOWNLOADS) + r"/([^)\s]+)", text))
    assert linked == published


@pytest.mark.pdf
def test_collect_gathers_every_edition(tmp_path):
    rows = catalog()
    collect(rows, tmp_path / "release")
    assert {p.name for p in (tmp_path / "release").iterdir()} == {p.name for p in editions(rows)}


def test_catalog_rejects_duplicate_and_permuted_studies():
    first, second, *rest = catalog()
    with pytest.raises(ValueError, match="exactly once"):
        validate(ROOT, [second, second, *rest])
    with pytest.raises(ValueError, match="Chapter 1"):
        validate(ROOT, [second, first, *rest])
    with pytest.raises(ValueError, match="Paper index"):
        validate(ROOT, [replace(first, slug=second.slug), replace(second, slug=first.slug), *rest])


def test_wrong_evidence_or_broken_cross_reference():
    first, second, *rest = catalog()
    with pytest.raises(ValueError, match="another game"):
        validate(ROOT, [replace(first, test=second.test), replace(second, test=first.test), *rest])
    with pytest.raises(ValueError, match="Missing test"):
        validate(ROOT, [replace(first, test=first.test + "_missing"), second, *rest])
    for bad in ["unknown", first.slug]:
        with pytest.raises(ValueError, match="related"):
            validate(ROOT, [replace(first, related=bad), second, *rest])


def test_a_successful_parameter_does_not_mask_a_skipped_check():
    study = next(row for row in catalog() if row.slug == "egyptian_ratscrew")
    report = ET.fromstring("""<testsuite>
    <testcase classname="tests.test_egyptian_ratscrew_nine" name="test_both_returns[0-0]"/>
    <testcase classname="tests.test_egyptian_ratscrew_nine" name="test_both_returns[0-1]"><skipped/></testcase>
    </testsuite>""")
    with pytest.raises(ValueError, match="Unverified"):
        check_cases(report, [study])
    with pytest.raises(ValueError, match="Missing result"):
        check_cases(ET.Element("testsuite"), [study])

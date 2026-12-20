"""Test the actual compiler and blinded artifact contract."""

from pypdf import PdfReader

from tools.review_mutations import ROOT, TARGETS, build


def test_pages_reproduce_without_editing_chapter(tmp_path):
    paths = [ROOT / "book/c01.typ", ROOT / "book/assets/boggle-paths.typ"]
    before = [p.read_bytes() for p in paths]
    first = build(tmp_path / "first")
    assert first == build(tmp_path / "second")
    assert {c["defect"] for c in first["cases"]} == set(TARGETS)
    assert len({c["id"] for c in first["cases"]}) == 7
    texts = {}
    for case in first["cases"]:
        pdf = tmp_path / "first" / case["pdf"]
        assert pdf.read_bytes() == (tmp_path / "second" / case["pdf"]).read_bytes()
        reader = PdfReader(pdf)
        assert len(reader.pages) == 1
        text = reader.pages[0].extract_text()
        assert "Boggle" in text
        assert all(c["id"] not in text for c in first["cases"])
        texts[case["defect"]] = text
    assert "then left to P" in texts["caption"]
    assert "then right to P" in texts["control"]
    assert "You already used that C" in texts["spoiler"]
    assert "You already used that C" not in texts["control"]
    assert before == [p.read_bytes() for p in paths]

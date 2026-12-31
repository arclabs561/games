import json
from fractions import Fraction

import pytest
from pypdf import PdfReader

from boggle.word_probability import RESULTS
from book.catalog import ROOT


@pytest.mark.pdf
@pytest.mark.parametrize(
    "edition",
    [
        "book/Games-Desktop.pdf",
        "book/Games-Phone.pdf",
        "boggle/boggle.pdf",
        "boggle/boggle-phone.pdf",
    ],
)
def test_printed_anagrams_match_exact_counts(edition):
    book = edition.startswith("book/")
    heading = "Word Paths per roll Rolls with word" if book else "Word Mean routes Appears"
    records = json.loads(RESULTS.read_text())["anagrams"]
    for number, page in enumerate(PdfReader(ROOT / edition).pages, start=1):
        text = " ".join(page.extract_text().split())
        if heading not in text:
            continue
        table = text.split(heading, 1)[1].split()
        if (
            "ATE" not in table[:9]
        ):  # The four-square example has the same heading but only TEA and EAT.
            continue
        for word in ("TEA", "ATE", "EAT"):
            record = records[word.lower()]
            mean = Fraction(record["expected_paths"])
            chance = Fraction(record["probability"])
            expected = [
                word,
                f"{mean:.3f}" if book else str(mean),
                format(chance, ".2%" if book else ".4%"),
            ]
            assert table[:3] == expected, f"{edition} page {number}, {word}"
            table = table[3:]
        return
    pytest.fail(f"{edition} missing anagram table headed {heading!r}")

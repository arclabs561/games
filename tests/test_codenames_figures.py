"""The committed SVG figures of the README are what `codenames/figures.py` draws, byte for byte."""

import re
from decimal import Decimal
from xml.etree import ElementTree

import pytest

from codenames import figures


@pytest.mark.parametrize("name", sorted(figures.FIGURES))
def test_committed_figure_is_current(name):
    committed = (figures.OUT / f"{name}.svg").read_bytes()
    assert figures.FIGURES[name]().encode("utf-8") == committed


def test_opening_board_matches_the_replay():
    case = (figures.RESULTS / "diagnostics" / "cases" / "c10-015.md").read_text()
    words = re.findall(r"\b([a-z]+) \([TONA]\)", case.split("## Arms")[0])
    assert len(words) == 25
    board = ElementTree.fromstring(figures.board())
    assert [tile.text for tile in board.findall("{*}text")] == words
    readme = (figures.HERE / "README.md").read_text()
    assert ", ".join(words) in readme
    assert re.findall(r"([a-z]+) \(A\)", case.split("## Arms")[0]) == ["coffee"]
    assert "COFFEE is the assassin" in readme


def test_cost_of_the_extra_guess_on_the_opening_board():
    case = (figures.RESULTS / "diagnostics" / "cases" / "c10-015.md").read_text()
    turns = case.split("## How each turn ends")[1].split("\n## ")[0]
    rows = [line.strip("|").split(" | ") for line in turns.splitlines() if line.startswith("| ")]
    outcomes = {
        fields[2]: (Decimal(fields[-3]), Decimal(fields[-2]))
        for fields in rows
        if fields[0].strip() == "potion" and fields[1] in ("LP", "P")
    }
    risk2, found2 = outcomes["planetary/2"]
    risk3, found3 = outcomes["planetary/3"]
    assert (risk2, risk3) == (Decimal("0.010"), Decimal("0.055"))
    assert 9 * (risk3 - risk2) > found3 - found2
    readme = (figures.HERE / "README.md").read_text()
    assert f"from {risk2:.1%} to {risk3:.1%}" in readme
    assert f"finds {found2:.2f} team words" in readme
    assert f"finds {found3:.2f}" in readme

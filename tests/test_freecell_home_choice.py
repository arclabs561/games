"""The published one-cell counterexample has independently checked wins and a loss."""

import json

import pytest

from freecell import home_choice as study
from freecell import native
from freecell.deals import ms_deal, parse_card
from freecell.rules import apply, moves, replay, start, won


def test_twenty_positions_are_closed_under_the_other_move_engine():
    # The producer uses brute.successors. This check uses rules.moves and keeps
    # literal columns throughout, so every successor must really be in the set.
    states = study.losing_positions()
    record = json.loads(study.RESULTS.read_text())
    positions = {(tuple(bytes(c) for c in cols), bytes(cells), f) for cols, cells, f in states}
    root, prefix = study.home_prefix()
    assert root in positions and len(prefix) == 10
    assert len(positions) == record["reachable"] == 20
    assert [list(f) for f in sorted({p[2] for p in positions})] == record["foundations"]
    assert {p[2] for p in positions} == {(0, 3, 4, 3), (0, 3, 5, 3)}
    for pos in positions:
        assert not won(study.RULES, pos)
        assert {child for _, child in moves(study.RULES, pos)} <= positions


def test_retained_cards_really_support_the_black_cards_in_both_wins():
    record = json.loads(study.RESULTS.read_text())
    for witness in record["wins"]:
        line = [tuple(m) for m in witness["line"]]
        assert replay(study.RULES, ms_deal(study.DEAL), line)
        assert study.hold_back(line) == witness["hold"]
        support = parse_card(witness["hold"])
        carried = parse_card("2C" if witness["hold"] == "3D" else "3C")
        assert line.index((carried, support)) < line.index((support, "home"))
        # The tenth home move was legal. Choosing it strands the board even
        # though a legal winning continuation exists from exactly this point.
        pos = start(study.RULES, ms_deal(study.DEAL))
        for move in line[:9]:
            pos = apply(study.RULES, pos, move)
        assert apply(study.RULES, pos, (support, "home")) == study.home_prefix()[0]


@pytest.mark.skipif(native.compiler() is None, reason="Solver B needs a C compiler")
def test_committed_record_is_reproducible():
    assert json.loads(study.RESULTS.read_text()) == json.loads(json.dumps(study.results()))

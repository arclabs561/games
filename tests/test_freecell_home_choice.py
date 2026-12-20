"""The published one-cell counterexample has independently checked wins and a loss."""

import json

import pytest

from freecell import home_choice as study
from freecell import native
from freecell.brute import successors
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


def test_every_printed_line_is_forced_after_filling_the_cell():
    def literal(pos):
        cols, cells, found = pos
        return tuple(tuple(col) for col in cols), tuple(cells), found

    root, _ = study.home_prefix()
    record = json.loads(study.RESULTS.read_text())
    starts = {
        apply(study.RULES, root, (parse_card(card), "cell")): line
        for card, line in record["forced"].items()
    }
    assert {literal(p) for p in starts} == set(successors(literal(root), 1))
    assert sorted(map(len, starts.values())) == [0, 0, 1, 1, 2, 2, 2, 3]
    seen = {literal(root)}
    for start_pos, line in starts.items():
        pos = start_pos
        seen.add(literal(pos))
        for move in line:
            child = apply(study.RULES, pos, tuple(move))
            assert set(successors(literal(pos), 1)) == {literal(child)}
            assert child[1] == start_pos[1]
            seen.add(literal(child))
            pos = child
        assert not successors(literal(pos), 1)
        assert not won(study.RULES, pos)
    assert len(seen) == record["reachable"] == 20


def test_two_moves_in_the_chapter_leave_the_cell_empty():
    record = json.loads(study.RESULTS.read_text())
    witness = next(w for w in record["wins"] if w["hold"] == "3D")
    line = [tuple(m) for m in witness["line"]]
    assert len(line[:9]) + 2 + len(line[12:]) == 170
    pos = start(study.RULES, ms_deal(study.DEAL))
    for move in line[:9]:
        pos = apply(study.RULES, pos, move)
    for source, target, tops in [
        ("2C", "3D", ("QD", "JS", "2C")),
        ("JS", "QD", ("JS", "9S", "2C")),
    ]:
        pos = apply(study.RULES, pos, (parse_card(source), parse_card(target)))
        assert not pos[1]
        assert [pos[0][i][-1] for i in (2, 3, 5)] == [parse_card(c) for c in tops]
    stored = start(study.RULES, ms_deal(study.DEAL))
    for move in line[:12]:
        stored = apply(study.RULES, stored, move)
    assert pos == stored
    for move in line[12:]:
        pos = apply(study.RULES, pos, move)
    assert won(study.RULES, pos)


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

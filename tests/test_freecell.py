"""FreeCell: the deal generator, the rules, both solvers, brute force, fences and certificates."""

import json
import re
from pathlib import Path

import pytest

from freecell import native
from freecell.brute import brute_winnable, reachable
from freecell.certificates import blocked_at_start, explain, static_stuck
from freecell.deals import (
    deal_columns,
    ms_deal,
    ms_order,
    ms_rand,
    name,
    parse_card,
    parse_layout,
    show,
)
from freecell.draw import figures
from freecell.fence import check, fence_a, fence_b
from freecell.open_levels import hunt_c, solve_b_layers, solve_c
from freecell.report import FAQ_ZERO_CELLS, by_level, least, load, published_least
from freecell.rules import Rules, apply, autoplay, can_stack, replay, safe, start
from freecell.small import orders
from freecell.solver import run_moves, solve
from freecell.survey import survey_a, survey_b

HERE = Path(__file__).parent.parent / "freecell"
needs_cc = pytest.mark.skipif(native.compiler() is None, reason="Solver B needs a C compiler")

# Rosetta Code, "Deal cards for FreeCell": the cards of games 1 and 617 in the order dealt.
GAME_1 = (
    "JD 2D 9H JC 5D 7H 7C 5H KD KC 9S 5S AD QC KH 3H 2S KS 9D QD JS AS AH 3C 4C 5C TS QH "
    "4H AC 4D 7S 3S TD 4S TH 8H 2C JH 7D 6D 8S 8D QS 6C 3D 8C TC 6S 9C 2H 6H"
)
GAME_617 = (
    "7D AD 5C 3S 5S 8C 2D AH TD 7S QD AC 6D 8H AS KH TH QC 3H 9D 6S 8D 3D TC KD 5H 9S 3C "
    "8S 7H 4D JS 4C QS 9C 9H 7C 6H 2C 2S 4S TS 2H 5D JC 6C JH QH JD KS KC 4H"
)
# The fc-solve FAQ ("I found a solution for MS Deal No. 11,982"): the layout, in rows.
DEAL_11982 = """
AH AS 4H AC 2D 6S TS JS
3D 3H QS QC 8S 7H AD KS
KD 6H 5S 4D 9H JH 9S 3C
JC 5D 5C 8C 9D TD KH 7C
6C 2C TH QH 6D TC 4S 7S
JD 7D 8H 9C 2H QD 4C 5H
KC 8D 2S 3S
"""
FROZEN_11982 = {"AC", "AS", "3H", "4H", "6H", "6S", "QC", "QS"}


def test_microsoft_rand_matches_the_c_runtime():
    rand = ms_rand(1)
    assert [next(rand) for _ in range(4)] == [41, 18467, 6334, 26500]


def test_deals_match_published_layouts():
    assert " ".join(map(name, ms_order(1))) == GAME_1
    assert " ".join(map(name, ms_order(617))) == GAME_617
    assert ms_deal(11982) == parse_layout(DEAL_11982)
    assert parse_layout(show(ms_deal(5))) == ms_deal(5)
    assert [len(col) for col in ms_deal(1)] == [7, 7, 7, 7, 6, 6, 6, 6]


def test_rules():
    assert can_stack(parse_card("5H"), parse_card("6S"))
    assert not can_stack(parse_card("5H"), parse_card("6D"))
    assert not can_stack(parse_card("5H"), parse_card("7S"))
    rules = Rules()
    found = (1, 1, 1, 1)  # every ace home
    assert safe(rules, found, parse_card("2H"))
    assert not safe(rules, (2, 1, 1, 2), parse_card("3S"))
    assert safe(rules, (2, 2, 2, 2), parse_card("3S"))
    pos = start(rules, ms_deal(1))
    with pytest.raises(ValueError):
        apply(rules, pos, (parse_card("AS"), "home"))  # the ace of spades is buried
    assert not replay(rules, ms_deal(1), [(parse_card("6H"), "home")])


def test_autoplay_plays_aces_and_twos():
    rules = Rules(cells=0, columns=2, ranks=2, suits=(0, 1))
    layout = ((parse_card("2C"), parse_card("AD")), (parse_card("2D"), parse_card("AC")))
    pos, made = autoplay(rules, start(rules, layout))
    assert len(made) == 4 and sum(pos[2]) == 4


def test_supermove_expands_to_legal_single_moves():
    # 9S 8H 7C 6D on one column, a 10D on another, one free cell and two empty columns.
    rules = Rules(cells=1, columns=4, ranks=10, suits=(0, 1, 2, 3))
    run = [parse_card(c) for c in ("9S", "8H", "7C", "6D")]
    rest = [c for c in rules.deck() if c not in run and c != parse_card("TD")]
    layout = (tuple(rest[:-1]) + tuple(run), (rest[-1], parse_card("TD")), (), ())
    pos = start(rules, layout)
    line = run_moves(run, parse_card("TD"), free=1, temps=2)
    for move in line:
        pos = apply(rules, pos, move)
    assert pos[0][1][-5:] == bytes([parse_card("TD"), *run])


def test_deal_11982_is_lost_with_four_cells_and_won_with_five():
    res = solve(Rules(), ms_deal(11982), use_supermoves=False)
    assert (res.verdict, res.states, res.most_home) == ("lost", 61643, 2)  # Sells (2026)
    assert {name(c) for c in res.frozen} == FROZEN_11982
    win = solve(Rules(cells=5), ms_deal(11982))
    assert win.verdict == "won" and replay(Rules(cells=5), ms_deal(11982), win.line)


def test_brute_force_on_11982_reaches_the_published_number_of_positions():
    # Columns in fixed places, free cells as a set, no autoplay: 84,767 in Sells (2026).
    assert reachable(ms_deal(11982), 4) == (84767, False, 2)


@needs_cc
def test_solver_b_on_11982_and_deal_1():
    lost, won = native.run([native.ms_problem(11982, 4), native.ms_problem(1, 4)])
    assert (lost.verdict, lost.states, lost.most_home) == ("lost", 83239, 2)
    assert {name(c) for c in lost.frozen} == FROZEN_11982
    assert won.verdict == "won" and replay(Rules(), ms_deal(1), won.line)
    # With its own autoplay, Solver B reaches exactly Solver A's 61,643 positions.
    auto, won = native.run([native.ms_problem(11982, 4), native.ms_problem(1, 4)], autoplay=True)
    assert (auto.verdict, auto.states, auto.frozen) == ("lost", 61643, lost.frozen)
    assert won.verdict == "won" and replay(Rules(), ms_deal(1), won.line)


# Small games: (ranks, suits, columns, cells). Every 7th deal of each.
SMALL = [
    (3, (0, 1), 2, 0),
    (3, (0, 1), 2, 1),
    (4, (0, 1), 2, 1),
    (4, (0, 1), 2, 2),
    (2, (0, 1, 2, 3), 2, 1),
    (4, (0, 1), 3, 0),
]


@needs_cc
@pytest.mark.parametrize("game", SMALL)
def test_solvers_agree_with_brute_force_on_small_decks(game):
    ranks, suits, columns, cells = game
    rules = Rules(cells=cells, columns=columns, ranks=ranks, suits=suits)
    layouts = [deal_columns(list(o), columns) for o in orders(rules, None, step=7)][:600]
    answers = native.run([native.deck_problem(rules, lay) for lay in layouts])
    for lay, b in zip(layouts, answers, strict=True):
        a = solve(rules, lay)
        brute = brute_winnable(lay, cells)
        assert brute == (a.verdict == "won") == (b.verdict == "won"), lay
        if brute:
            assert replay(rules, lay, a.line) and replay(rules, lay, b.line)
        else:
            assert a.frozen == b.frozen
            if cells == 0:
                assert static_stuck(lay) <= a.frozen
        if static_stuck(lay) and cells == 0 or blocked_at_start(lay, cells):
            assert not brute


@needs_cc
@pytest.mark.parametrize("game", SMALL)
def test_solver_c_agrees_with_solver_b_on_small_decks(game, tmp_path):
    # Both play safe cards home; on a lost deal both list every reachable position, so the
    # counts must be equal, and so must the cards that never move.
    ranks, suits, columns, cells = game
    rules = Rules(cells=cells, columns=columns, ranks=ranks, suits=suits)
    layouts = [deal_columns(list(o), columns) for o in orders(rules, None, step=7)][:600]
    problems = [native.deck_problem(rules, lay) for lay in layouts]
    b_answers = native.run(problems, autoplay=True)
    for lay, b, c in zip(layouts, b_answers, solve_c(problems, tmp_path), strict=True):
        assert b.verdict == c["verdict"], lay
        if b.verdict == "lost":
            assert (b.states, b.most_home, b.frozen) == (
                c["states"],
                c["most_home"],
                frozenset(c["frozen"]),
            )


@needs_cc
def test_solver_c_on_microsoft_deals(tmp_path):
    cases = [(11982, 4), (11982, 3), (1, 0), (617, 1), (6, 1)]
    problems = [native.ms_problem(d, k) for d, k in cases]
    c_answers = solve_c(problems, tmp_path, layers=True)
    b_layers = solve_b_layers(problems)
    for b, c, bl in zip(native.run(problems, autoplay=True), c_answers, b_layers, strict=True):
        # Solver B in depth, Solver B by layers and Solver C: the same positions, layer by
        # layer for the two layered searches.
        assert (b.verdict, b.states) == (c["verdict"], c["states"]) == (bl["verdict"], bl["states"])
        assert c["layers"] == bl["layers"] and sum(r[4] for r in c["layers"]) == c["states"]
        assert c["frozen"] == bl["frozen"] == sorted(b.frozen)
    assert c_answers[0]["states"] == 61643 and set(map(name, c_answers[0]["frozen"])) == (
        FROZEN_11982
    )
    # Positions waiting for a higher layer go to files when memory is short; with a limit
    # of one byte every one does, and the count stays the same.
    (small,) = solve_c(problems[:1], tmp_path, memory=1)
    assert small["states"] == 61643
    # Split into sublayers, both layered solvers give the same counts again, layer by layer,
    # and the same sublayers (5,880 for 11982, the largest of 1,936 positions).
    c_fine = solve_c(problems, tmp_path, layers=True, fine=True)
    b_fine = solve_b_layers(problems, fine=True)
    for c, cf, bf in zip(c_answers, c_fine, b_fine, strict=True):
        assert c["layers"] == cf["layers"] == bf["layers"]
        assert cf["sublayers"] == bf["sublayers"] and cf["frozen"] == bf["frozen"]
    assert (c_fine[0]["sublayers"], c_fine[0]["largest_sublayer"]) == (5880, 1936)
    (spilled,) = solve_c(problems[:1], tmp_path, memory=1, fine=True)
    assert spilled["states"] == 61643 and not list(tmp_path.glob("fc-c-*"))


@needs_cc
def test_horne_rule_keeps_every_verdict_and_both_layered_solvers_count_alike(tmp_path):
    # Horne's rule plays more cards home than rules.safe; on deals 1 to 60 with one cell the
    # verdicts are the same, the counts differ on some, and the two solvers agree on each.
    problems = [native.ms_problem(d, 1) for d in range(1, 61)]
    plain = solve_c(problems, tmp_path, cap=300_000)
    horne = solve_c(problems, tmp_path, cap=300_000, horne=True)
    lost = [i for i, a in enumerate(plain) if a["verdict"] == "lost"]
    assert [plain[i]["verdict"] for i in range(60)] == [horne[i]["verdict"] for i in range(60)]
    differ = [i for i in lost if plain[i]["states"] != horne[i]["states"]]
    assert [i + 1 for i in differ] == [3, 12, 18, 20, 41, 46, 50, 52]
    b_horne = solve_b_layers([problems[i] for i in differ], horne=True)
    assert [b["states"] for b in b_horne] == [horne[i]["states"] for i in differ]


@needs_cc
def test_solver_c_hunt_gives_lines_that_replay(tmp_path):
    for deal, cells in ((164, 0), (2, 1)):
        ans = hunt_c(native.ms_problem(deal, cells), tmp_path, 50_000_000)
        assert ans.verdict == "won" and replay(Rules(cells=cells), ms_deal(deal), ans.line)
    # On a lost level the hunt runs out of positions; in increasing order of sublayers it
    # searches each position once.
    assert hunt_c(native.ms_problem(11982, 4), tmp_path, 0).verdict == "exhausted"
    full = hunt_c(native.ms_problem(11982, 4), tmp_path, 0, complete=True)
    assert (full.verdict, full.states) == ("exhausted", 61643)
    # On small decks, the complete hunt wins exactly the deals the brute force wins.
    rules = Rules(cells=1, columns=2, ranks=4, suits=(0, 1))
    for order in list(orders(rules, None, step=97))[:200]:
        lay = deal_columns(list(order), 2)
        ans = hunt_c(native.deck_problem(rules, lay), tmp_path, 0, complete=True)
        assert (ans.verdict == "won") == brute_winnable(lay, 1), lay
        assert ans.verdict != "won" or replay(rules, lay, ans.line)


def test_blocked_at_the_start_matches_the_faq():
    # FreeCell FAQ: with zero free cells, 1,325 of the first 32,000 deals are blocked at the
    # start, and the first few are 1, 23, 25, 28, 46 and 51.
    blocked = [d for d in range(1, 32001) if blocked_at_start(ms_deal(d), 0)]
    assert len(blocked) == 1325 and blocked[:6] == [1, 23, 25, 28, 46, 51]
    assert not blocked_at_start(ms_deal(1), 1)


def test_no_zero_cell_win_has_stuck_cards():
    assert not any(static_stuck(ms_deal(d)) for d in FAQ_ZERO_CELLS)


def test_fences_of_both_solvers_check_and_a_broken_one_fails():
    for deal, cells in ((1, 1), (6, 2)):
        fa = fence_a(deal, cells)
        assert check(ms_deal(deal), cells, fa, autoplay=True)[0]
        broken = set(fa)
        broken.discard(max(broken))
        assert not check(ms_deal(deal), cells, broken, autoplay=True)[0]
        if native.compiler():
            assert check(ms_deal(deal), cells, fence_b(deal, cells), autoplay=False)[0]


def test_published_list_and_the_survey_agree_on_the_first_deals():
    pub = published_least()
    assert len(pub) == 32000 and pub[11982] == 5
    assert sorted(d for d, c in pub.items() if c == 0) == FAQ_ZERO_CELLS
    for deal in (1, 2, 3, 6):
        recs = survey_a(deal)
        assert recs[-1]["verdict"] == "won" and recs[-1]["replay"]
        assert recs[-1]["cells"] == pub[deal]


@needs_cc
def test_survey_b_on_the_first_deals():
    pub = published_least()
    recs = survey_b(list(range(1, 13)))
    won = {r["deal"]: r["cells"] for r in recs if r["verdict"] == "won"}
    assert won == {d: pub[d] for d in range(1, 13)}
    assert all(r["replay"] for r in recs if r["verdict"] == "won")


def test_swapping_two_aces_of_11982_makes_it_won_with_three_cells():
    # FreeCell FAQ: 11982 is won with three free cells if the A♠ and A♦ change places.
    ace_s, ace_d = parse_card("AS"), parse_card("AD")
    swap = {ace_s: ace_d, ace_d: ace_s}
    layout = tuple(tuple(swap.get(c, c) for c in col) for col in ms_deal(11982))
    assert solve(Rules(cells=2), layout).verdict == "lost"
    won = solve(Rules(cells=3), layout)
    assert won.verdict == "won" and replay(Rules(cells=3), layout, won.line)


def test_readme_transcript_is_what_the_commands_print():
    text = (HERE / "README.md").read_text()
    blocks = re.findall(r"```console\n(.*?)```", text, re.S)
    assert blocks
    for block in blocks:
        lines = block.strip().splitlines()
        for command, output in zip(lines[::2], lines[1::2], strict=True):
            deal, cells = command.split("freecell.certificates ")[1].split()
            assert explain(int(deal), int(cells)) == output


def test_committed_pictures_are_what_the_script_writes():
    for file, svg in figures().items():
        assert (HERE / "results" / file).read_text() == svg, file


def test_summary_files_agree_with_each_other_and_the_readme():
    summary = json.loads((HERE / "results" / "f1.json").read_text())
    rows = [line.split("\t") for line in (HERE / "results" / "least_cells.tsv").open()][1:]
    assert len(rows) == 32000
    pub = published_least()
    for deal, a, b, p in rows:
        assert int(p) == pub[int(deal)]
        assert b == "?" or int(b) == int(p)
        assert a == "?" or b == "?" or a == b
    assert summary["A and B"]["disagree"] == [] == summary["A and B"]["frozen cards differ"]
    readme = (HERE / "README.md").read_text()
    for cells, row in summary["either solver"].items():
        line = f"| {cells} | {row['lost']:,} | {row['won']:,} | {row['undecided']:,} |"
        assert line in readme


def test_open_levels_summary_and_readme_agree():
    from freecell.open_levels import summary

    committed = json.loads((HERE / "results" / "open_levels.json").read_text())
    assert summary() == committed
    assert committed["differ from the published list"] == []
    readme = (HERE / "README.md").read_text()
    for cells, row in committed["by level"].items():
        assert f"| {cells} | {row['lost']:,} | {row['won']:,} | {row['undecided']:,} |" in readme
    layouts = {deal: ms_deal(deal) for deal in (9499, 17760)}
    for level in committed["levels"]:
        if level["verdict"] == "won":
            line = [(c, d) for c, d in level["line"]]
            rules = Rules(cells=level["cells"])
            assert replay(rules, layouts[level["deal"]], line)
            assert f"a line of {level['moves']} moves that replays" in readme
        if level["verdict"] == "lost":
            states = level["positions"]["c"]
            assert level["positions"]["bl"] == states and f"{states:,} positions" in readme


@pytest.mark.parametrize("reverse", [False, True])
def test_rerun_reconciles_partial_results_and_reports_conflicts(tmp_path, reverse):
    full, part = tmp_path / "full", tmp_path / "part"
    full.mkdir()
    part.mkdir()

    def record(k, verdict):
        return json.dumps({"deal": 1, "cells": k, "verdict": verdict}) + "\n"

    a = full / "survey-a-full.jsonl"
    b = part / "survey-a-cells1.jsonl"
    a.write_text(record(0, "lost") + record(1, "unknown") + record(2, "won"))
    b.write_text(record(1, "won"))
    folders = [part, full] if reverse else [full, part]
    assert least(load(folders, "a")) == {1: 1}
    a.write_text(record(1, "lost"))
    with pytest.raises(ValueError) as error:
        load(folders, "a")
    assert str(a) in str(error.value) and str(b) in str(error.value)


def test_minimum_requires_matching_bounds():
    lone_win = [{"deal": 1, "cells": 2, "verdict": "won"}]
    assert least(lone_win) == {1: None}
    high_loss = [{"deal": 2, "cells": 2, "verdict": "lost"}]
    assert by_level(high_loss, [2])[0]["lost"] == 1
    assert least([{"deal": 2, "cells": 4, "verdict": "lost"}]) == {2: 5}
    with pytest.raises(ValueError, match="won at 1 cells but lost at 2"):
        least([*high_loss, {"deal": 2, "cells": 1, "verdict": "won"}])


def test_explicit_loss_coverage_does_not_infer_lower_levels():
    from freecell.report import loss_coverage

    a = [{"deal": 1, "cells": 2, "verdict": "lost"}]
    b = [
        {"deal": 1, "cells": 2, "verdict": "lost"},
        {"deal": 1, "cells": 1, "verdict": "lost"},
        {"deal": 2, "cells": 1, "verdict": "unknown"},
    ]
    coverage = loss_coverage(a, b)
    assert coverage["explicit lost levels"] == 2
    assert coverage["both"] == 1
    assert coverage["B only"] == [[1, 1]]
    assert coverage["by level"]["0"] == {"both": 0, "A only": 0, "B only": 0}


def test_stored_survey_loss_coverage():
    summary = json.loads((HERE / "results" / "f1.json").read_text())
    a = summary["certificates (Solver A)"]
    b = summary["certificates (Solver B)"]
    # The stored intersection equals all of A's explicit losses, so A is a subset.
    assert (
        sum(row["lost"] for row in a.values())
        == summary["A and B"]["lost levels both decide"]
        == 64386
    )
    assert sum(row["lost"] for row in b.values()) == 64457
    assert {k: b[k]["lost"] - a[k]["lost"] for k in b} == {"0": 2, "1": 49, "2": 20, "3": 0, "4": 0}
    readme = (HERE / "README.md").read_text()
    for k in b:
        assert (
            f"| {k} | {b[k]['lost']:,} | {a[k]['lost']:,} | {b[k]['lost'] - a[k]['lost']} |"
            in readme
        )


def test_reconciled_chart_retains_every_deal_and_open_case():
    from freecell.draw import least_counts

    counts = least_counts()
    assert counts == {
        "0": 69,
        "1": 6218,
        "2": 19091,
        "3": 6419,
        "4": 198,
        "5 or more": 1,
        "undecided": 4,
    }
    assert sum(counts.values()) == 32000


def test_11982_red_aces_and_empty_spaces_cannot_be_combined():
    from freecell.brute import bottleneck

    result = bottleneck(ms_deal(11982), 4)
    assert result == json.loads((HERE / "results" / "bottleneck-11982.json").read_text())
    assert result["positions"] == 84767
    assert result["foundations"] == [
        [0, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 2, 0],
        [0, 1, 0, 0],
        [0, 2, 0, 0],
    ]
    assert all(columns <= 1 and (not columns or cells <= 1) for cells, columns in result["space"])


def test_27708_necessary_foundation_moves_conflict():
    rows = [
        tuple(map(int, line.split()))
        for line in (HERE / "results/runs/layers-bl-27708-1.tsv").read_text().splitlines()[1:]
    ]
    assert len(rows) == 51
    assert sum(row[4] for row in rows) == 277578773
    followups = json.loads((HERE / "results/open_levels.json").read_text())
    level = next(r for r in followups["levels"] if r["deal"] == 27708)
    assert level["positions"]["c"] == level["positions"]["bl"] == sum(row[4] for row in rows)
    assert max(row[0] for row in rows) == 7
    assert max(row[3] for row in rows) == 6
    assert max(row[0] + row[3] for row in rows) == 9
    assert any(row[0] >= 4 for row in rows)
    assert any(row[3] >= 6 for row in rows)
    assert not any(row[0] >= 4 and row[3] >= 6 for row in rows)
    assert max(sum(row[:4]) for row in rows) == 12
    # A request is a lower bound in each suit. Test every request up to the
    # first impossible rank, including combinations absent as exact layers.
    from itertools import product

    for c, d, h, s in product(range(9), range(3), range(4), range(8)):
        possible = any(x >= c and y >= d and z >= h and w >= s for x, y, z, w, _ in rows)
        assert possible == (c <= 7 and d <= 1 and h <= 2 and s <= 6 and c + s <= 9)
    assert {(c, 1, 2, 9 - c) for c in range(3, 8)} <= {row[:4] for row in rows}


def test_recovered_unshared_losses_are_explicit_unknowns():
    from freecell.coverage import SOURCES
    from freecell.report import loss_coverage

    result = json.loads((HERE / "results/loss-coverage.json").read_text())
    assert result["sources"] == SOURCES
    coverage = result["coverage"]
    records = coverage["unshared records"]
    assert len(records) == 71
    assert all(r["A"]["verdict"] == "unknown" and r["B"]["verdict"] == "lost" for r in records)
    assert all(
        (r["deal"], r["cells"]) == (r[s]["deal"], r[s]["cells"])
        for r in records
        for s in ("A", "B")
    )
    assert (
        loss_coverage([r["A"] for r in records], [r["B"] for r in records])["B only"]
        == coverage["B only"]
    )
    assert coverage["A only"] == []
    assert coverage["both"] == 64386 and coverage["explicit lost levels"] == 64457
    assert [r["deal"] for r in records if r["cells"] == 0] == [11747, 27962]
    assert not ({(20410, 1), (27708, 1)} & {(r["deal"], r["cells"]) for r in records})


def test_recover_coverage_from_local_compute_commits():
    import os

    from freecell.coverage import recover

    repo = os.environ.get("FREECELL_SURVEY_REPO")
    if not repo:
        pytest.skip("set FREECELL_SURVEY_REPO to a clone containing the three compute commits")
    assert recover(Path(repo)) == json.loads((HERE / "results/loss-coverage.json").read_text())

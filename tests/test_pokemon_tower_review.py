"""The Tower review's summary follows from its archived streak lengths."""

import json

import numpy as np
import pytest

from pokemon.tower_review import DATA, HERE, gap, load, ranks, report, spearman


@pytest.fixture(scope="module")
def summary():
    return report()


def test_committed_summary_is_what_the_script_writes(summary):
    assert (HERE / "tower-review.json").read_text() == json.dumps(summary, indent=2) + "\n"


def test_note_quotes_the_summary(summary):
    note = (HERE / "tower-review.md").read_text().replace("−", "-")
    level50 = summary["set_lookup"]["level50"]
    rows = [
        ("All IVs 31", summary["ivs"]["means"][::2], summary["ivs"]["perfect_minus_archived"]),
        ("Slaking lead", summary["slaking"]["means"][::-1], summary["slaking"]["gap"]),
        ("Look up possible", level50["means"][:2], level50["lookup_minus_base"]),
    ]
    for label, (before, after), g in rows:
        line = next(x for x in note.splitlines() if x.startswith(f"| {label}"))
        low, high = g["interval"]
        assert line.endswith(
            f"| {before:.2f} | {after:.2f} | {g['mean']:+.2f} | {low:.2f} to {high:.2f} |"
        )
    for n, row in summary["shared_members"].items():
        low, high = row["gain_interval"]
        assert f"| {n} | {row['raw']:.2f} | {row['shared']:.2f} | {low:.2f} to {high:.2f} |" in note


def test_p34_rows_match_the_independent_archive():
    archive = json.loads((HERE / "p34.json").read_bytes())["rows"]
    copied = load("iv-and-human-teams.json")["p34_schedules_old_trainer"][:3]
    assert [(r["team"], r["lengths"]) for r in copied] == [
        (r["team"], r["lengths"]) for r in archive
    ]


def test_every_archived_length_is_a_possible_streak():
    rechecks, lookup = load("rechecks.json"), load("set-list-player.json")
    for lengths in (
        rechecks["level50_210_teams"]["lengths"],
        rechecks["slaking_vs_p34_iv31"],
        load("gene-evidence.json")["fresh_lengths"],
        lookup["level50_210_teams"],
        lookup["level100"]["lengths"],
    ):
        x = np.array(lengths, float)
        assert x.min() >= 0 and x.max() <= 70 and (x == x.round()).all()


def test_tied_ranks_are_averaged():
    assert ranks([5, 1, 5, 9]).tolist() == [1.5, 0, 1.5, 3]
    assert spearman([1, 2, 2, 3], [3, 2, 2, 1]) == pytest.approx(-1)


def test_gap_pairs_schedules():
    old = np.arange(12.0).reshape(3, 4)
    assert gap(old + 2, old) == dict(mean=2.0, interval=[2.0, 2.0])


def test_plans_are_archived():
    assert all((DATA / f"PLAN{i}.md").is_file() for i in (5, 6, 7))

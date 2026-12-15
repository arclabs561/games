"""Check Yahtzee claims against opening rolls and reachable bonus totals."""

import csv
from pathlib import Path


def test_repeated_face_count_matches_openings():
    root = Path(__file__).resolve().parents[1] / "yahtzee"
    with (root / "openings.csv").open() as f:
        paired = sum(int(r["ways"]) for r in csv.DictReader(f) if len(set(r["roll"])) < 5)
    assert f"{paired:,} contain a repeated face" in (root / "README.md").read_text()


def test_bonus_cap_counts_match_reachable_totals():
    root = Path(__file__).resolve().parents[1] / "yahtzee"
    from yahtzee.rules import OFFICIAL
    from yahtzee.solver import upper_totals

    totals = upper_totals(OFFICIAL, OFFICIAL.threshold)
    reachable = sum(len(row) for row in totals.values())
    missing_cap = sum(OFFICIAL.threshold not in row for row in totals.values())
    example = OFFICIAL.dice * (1 + 5 + 6)
    method = (root / "results/method.md").read_text()
    assert f"At {OFFICIAL.threshold} there are {missing_cap} more" in method
    assert f"give only {example}" in method
    assert f"= {reachable:,} reachable pairs" in method

"""Recount recorded trials and reject mismatched controls."""

from pathlib import Path

import pytest

from pokemon.p53_report import read
from pokemon.p74_analysis import analyze, audit_row


def test_archive_recounts_and_rejects_player_leak():
    raw = read(Path("pokemon/results/p74.json"))
    assert analyze(raw) == raw["summary"]
    row = raw["rows"][0][0]
    row["candidates"][-1]["program"] = [["always", "damage"]]
    with pytest.raises(ValueError, match="Player leak"):
        audit_row(row)


def test_corrupt_mating_record():
    row = read(Path("pokemon/results/p74.json"))["rows"][0][1]
    row["candidates"][8]["draws"][0] = [0, 0, 0]
    with pytest.raises(ValueError, match="Parent pool"):
        audit_row(row)

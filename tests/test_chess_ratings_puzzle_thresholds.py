"""The first crossing of a curve need not describe its final value."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from chess_ratings import puzzle_thresholds as pt


def test_count_changes_in_both_directions_including_exact_hits():
    assert pt.classify([0.4, 0.5, 0.6]) == "up once"
    assert pt.classify([0.5, 0.5, 0.4]) == "down once"
    assert pt.classify([0.4, 0.6, 0.4]) == "multiple"
    assert pt.classify([0.4, 0.45, 0.4]) == "always below"
    assert pt.classify([0.5, 0.8, 0.7]) == "always at or above"


def test_stored_examples_multiply_conditional_move_probabilities():
    result = json.loads(pt.OUT.read_text())
    assert result["split"] == "val" and result["grid"] == list(pt.GRID)
    counts = result["counts"]
    assert sum(counts.values()) == result["curves"] == 10000
    for kind, n in counts.items():
        assert sum(row[kind] for row in result["by_moves_4_or_more_pooled"].values()) == n
    for kind, example in result["examples"].items():
        p = np.prod(example["conditional_by_move"], axis=0)
        assert p == pytest.approx(example["probabilities"], abs=2e-6)
        assert pt.classify(p) == kind
    multiple = result["examples"]["multiple"]
    assert multiple["id"] == "YBAfU"
    assert [round(multiple["probabilities"][pt.GRID.index(r)], 3) for r in [1500, 2300, 3000]] == [
        0.530,
        0.922,
        0.217,
    ]


def test_recompute_with_archived_validation_curves():
    repo = Path(__file__).resolve().parents[1]
    if subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", pt.SOURCE], capture_output=True
    ).returncode:
        pytest.skip("R1 compute commit unavailable in this checkout")
    assert pt.analyze(pt.validation(repo)) == json.loads(pt.OUT.read_text())

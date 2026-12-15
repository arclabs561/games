"""Check threshold conventions against score atoms and the literal strategy vocabulary."""

import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from yahtzee.glenn import GLENN
from yahtzee.rules import OFFICIAL
from yahtzee.solver import Tables
from yahtzee.source_checks import RESULTS, comparison


def test_saved_source_comparison_and_score_atoms():
    report = comparison()
    assert json.loads(RESULTS.read_text()) == report
    with (Path(__file__).parent.parent / "yahtzee/distribution.csv").open() as f:
        rows = list(csv.DictReader(f))
    atoms = {int(r["score"]): Fraction(r["probability"]) for r in rows}
    for row in report["rows"]:
        n = row["threshold"]
        # Independently parse the CSV as exact decimal rationals. The production
        # reader uses numpy, and the source comparison sums floating-point atoms.
        ge = sum((p for s, p in atoms.items() if s >= n), Fraction())
        gt = sum((p for s, p in atoms.items() if s > n), Fraction())
        assert ge - gt == atoms[n]
        if row["complement"]:
            total = sum(atoms.values(), Fraction())
            ge, gt = total - ge, total - gt
        assert row["at_least"] == pytest.approx(float(ge), rel=1e-13, abs=0)
        assert row["strictly_above"] == pytest.approx(float(gt), rel=1e-13, abs=0)
    assert [r["threshold"] for r in report["rows"] if not r["matches_at_least"]] == [50, 100]
    assert not any(r["matches_strictly_above"] for r in report["rows"])


def test_glenn_default_never_keeps_one_die_from_a_repeated_face():
    t = Tables(OFFICIAL)
    single = np.array([len(k) == 1 for k in t.keeps])
    repeated = np.array([[bool(k) and r.count(k[0]) > 1 for k in t.keeps] for r in t.rolls])
    # Keep rules do not read the upper total or reroll count. Test all filled-box
    # masks and both bonus flags, even including impossible score cards.
    for flag in (0, 1):
        for first in range(0, 8192, 128):
            states = np.array([t.index(m, 0, flag) for m in range(first, first + 128)])
            choices = GLENN.keeps(t, states, 2)
            assert not np.any(single[choices] & repeated[np.arange(len(t.rolls)), choices])

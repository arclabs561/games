"""Randomization tests give known exact values and hold their level."""

import json

import numpy as np
import pytest

from pokemon.p92_analysis import report as p92_report
from pokemon.tower_pvalues import HERE, flips, holm, report, shuffles


def test_exact_sign_flips():
    assert flips([1, 1, 1, 1, 1, 1]) == 2 / 64
    assert flips([1, -1]) == 1


def test_sampled_flips_agree_with_the_exact_count():
    d = np.array([3, 1, -2, 4, 2, -1, 5, 1, 0.5, 2, -3, 1, 2, 1, -1, 2])
    padded = np.concatenate([d, [0]])  # The zero changes no sum but forces sampling.
    assert flips(padded) == pytest.approx(flips(d), abs=0.005)


def test_null_data_reject_about_one_time_in_twenty():
    rng = np.random.default_rng(1)
    ps = [flips(rng.normal(size=12)) for _ in range(1000)]
    assert 0.03 < np.mean(np.array(ps) <= 0.05) < 0.07


def test_shuffles_find_separated_sets_only():
    x = np.arange(10.0)
    assert shuffles(x, x) == 1
    assert shuffles(x + 50, x) < 0.001


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_committed_values_and_table_match_the_records():
    out = report()
    assert (HERE / "tower-pvalues.json").read_text() == json.dumps(out, indent=2) + "\n"
    note = (HERE / "p92.md").read_text()
    assert len(out["primary"]) == 6
    for row in out["primary"].values():
        value = row["p"]
        shown = f"{value:.4f}" if value >= 0.00005 else f"{value:.5f}"
        assert f"| {shown} | {row['holm']:.4f} |" in note


def test_p92_note_quotes_its_summary():
    raw = json.loads((HERE / "p92.json").read_bytes())
    s = p92_report(raw)
    assert (HERE / "p92-summary.json").read_text() == json.dumps(s, indent=2) + "\n"
    note = " ".join((HERE / "p92.md").read_text().replace("−", "-").split())
    for arm, mean in s["means"].items():
        assert f"| {mean:.2f} | {s['silver'][arm]} |" in note
    for k in ("public_minus_usual", "revealed_minus_public", "revealed_minus_usual"):
        low, high = s[k]["interval"]
        assert f"{s[k]['mean']:.2f}" in note and f"{low:.2f} to {high:.2f}" in note

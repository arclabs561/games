"""Requirement checks for the full factorial IV decomposition."""

import json

import numpy as np
import pytest

from pokemon import p106
from pokemon.overnight import HERE
from pokemon.p106_report import analyze, audit, basis, coefficients, cross_energy


def test_additive_and_pairwise_surface():
    x = np.array([[1 if g & (1 << j) else -1 for j in range(6)] for g in range(64)])
    y = 0.5 + 0.12 * x[:, 0] - 0.08 * x[:, 3] + 0.04 * x[:, 1] * x[:, 5]
    c = coefficients(y)
    expected = np.zeros(64)
    expected[0], expected[1], expected[8], expected[34] = 0.5, 0.12, -0.08, 0.04
    np.testing.assert_allclose(c, expected, atol=1e-15)
    assert audit(y, c)["reconstruction_max_error"] < 1e-12
    np.testing.assert_allclose(basis().T @ basis(), np.eye(64) * 64)


def test_cross_products_exclude_same_replicate_noise_and_keep_negative():
    c = np.array([[1.0, 2.0], [-1.0, 3.0], [2.0, -1.0], [-2.0, 4.0]])
    direct = np.mean([c[r] * c[s] for r in range(4) for s in range(4) if r != s], axis=0)
    np.testing.assert_allclose(cross_energy(c), direct)
    assert cross_energy(c)[0] < 0
    with pytest.raises(ValueError):
        cross_energy(c[:1])


def test_zero_surface_and_endpoint_contrast():
    raw = ["0" * 256, "1" * 256, "01" * 128]
    result = analyze(raw)
    assert len(result["pairs"]) == 15
    assert result["summary"]["high_minus_low"]["mean"] == pytest.approx(1 / 3)
    assert result["energy"]["1"]["mean"] == pytest.approx(1 / 12)
    assert result["energy"]["2"]["mean"] == 0
    assert result["energy"]["3plus"]["mean"] == 0


def test_published_outcomes_reproduce_analysis():
    result = json.loads((HERE / "results/p106.json").read_bytes())
    calculated = analyze([c["result"] for c in result["cases"]])
    for key, value in calculated.items():
        assert result[key] == value
    assert len(result["cases"]) == p106.N
    assert sum(result["statuses"].values()) == p106.N * 256
    assert result["audit"]["parseval_max_error"] < 1e-12


def test_independent_noise_averages_to_true_expected_energy():
    replicates = np.array([[[0.3 + a], [0.3 + b]] for a in [-0.2, 0.2] for b in [-0.2, 0.2]])
    assert cross_energy(replicates).mean() == pytest.approx(0.3**2)
    assert (replicates**2).mean() == pytest.approx(0.3**2 + 0.2**2)

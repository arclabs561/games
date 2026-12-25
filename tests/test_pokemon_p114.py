"""Check P114 gradients and separation of proposal and test outcomes."""

import numpy as np
import pytest

from pokemon.p114_model import interval, propose, relaxed


def test_pathwise_gradient_matches_fixed_noise_finite_difference():
    logits = np.array([0.3, -0.7, 1.1, 0.0])
    utilities = np.array([2.0, -1.0, 4.0, 0.5])
    noise = np.array([-0.3, 0.8, 0.0, 1.2])
    _, gradient = relaxed(logits, utilities, noise)
    numeric = []
    for i in range(4):
        step = np.zeros(4)
        step[i] = 1e-6
        numeric.append(
            (
                relaxed(logits + step, utilities, noise)[0]
                - relaxed(logits - step, utilities, noise)[0]
            )
            / 2e-6
        )
    np.testing.assert_allclose(gradient, numeric, rtol=1e-6, atol=1e-8)
    assert abs(sum(gradient)) < 1e-12


def test_constant_utility_has_zero_gradient_and_unique_hard_draws():
    _, gradient = relaxed(np.zeros(8), np.ones(8), np.arange(8))
    np.testing.assert_allclose(gradient, 0, atol=1e-12)
    for arm in ("uniform", "relaxed"):
        picks, probabilities = propose(np.arange(24), 114, arm)
        assert len(picks) == len(set(picks)) == 4
        assert all(0 <= i < 24 for i in picks)
        assert sum(probabilities) == pytest.approx(1)
    assert propose(np.arange(24), 114, "relaxed")[1][-1] > 1 / 24


def test_interval_respects_paired_groups_and_rejects_partial_run():
    assert interval([[2.0] * 5] * 12)["interval"] == [2.0, 2.0]
    varied = interval([[float(g)] * 5 for g in range(12)])
    assert varied["interval"][0] < varied["mean"] < varied["interval"][1]
    with pytest.raises(ValueError):
        interval([[0.0] * 5])


def test_postrun_verifier_rejects_changed_sources(tmp_path):
    from pokemon.p55 import digest
    from pokemon.p114_audit import verify_sources

    source = tmp_path / "model.py"
    source.write_text("original")
    manifest = {"files": {"model.py": digest(source)}}
    assert verify_sources(manifest, tmp_path)["all_match"]
    source.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        verify_sources(manifest, tmp_path)

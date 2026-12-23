import json

import pytest

from pokemon.frontier_uncertainty import HERE, holm, report, sensitivity


def test_exact_reference_distribution_and_zeros():
    assert sensitivity([1] * 5)["sign_p"] == 2 / 32
    assert sensitivity([0] * 5)["sign_p"] == 1
    assert sensitivity([1, 0, 0, 0, 0])["sign_p"] == 1
    assert sensitivity([1, 2, -3, 4, -5])["sign_p"] == sensitivity([-1, -2, 3, -4, 5])["sign_p"]
    assert sensitivity([64] * 5)["leave_one_out_range"] == [1, 1]
    with pytest.raises(ValueError):
        sensitivity([1] * 4)


def test_holm_respects_order_and_monotonicity():
    assert holm([0.04, 0.001, 0.02, 0.03]) == pytest.approx([0.06, 0.004, 0.06, 0.06])


def test_recorded_sensitivity():
    data = report()
    assert data == json.loads((HERE / "uncertainty.json").read_bytes())
    assert [r["mean"] for r in data["p46"]] == pytest.approx([0.075, 0.05, 0.028125, 0.13125])
    assert all(r["holm_p"] >= 0.05 for r in data["p46"])

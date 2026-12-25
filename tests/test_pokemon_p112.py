"""P112 optimizer direction and legal allocation requirements."""

import json

import numpy as np
import pytest

from pokemon.overnight import HERE
from pokemon.p112 import summarize
from pokemon.p112_ops import Search, decode


def test_allocation_constraints_and_shift_invariance():
    rng = np.random.default_rng(112)
    for x in [*rng.normal(size=(100, 6)) * 10, np.array([1e4, 0, 0, 0, 0, 0]), np.zeros(6)]:
        ev = decode(x)
        assert sum(ev.values()) == 508
        assert all(type(v) is int and 0 <= v <= 252 and v % 4 == 0 for v in ev.values())
        assert decode(x + 100) == ev
    with pytest.raises(ValueError):
        decode([float("nan")] * 6)


@pytest.mark.parametrize("arm", ["cma", "snes"])
def test_updates_move_toward_preferred_coordinate_and_stay_positive(arm):
    optimizer = Search(arm)
    z = np.zeros((6, 6))
    z[:, 0] = [3, 2, 1, -1, -2, -3]
    for _ in range(3):
        old = optimizer.mean.copy()
        points = optimizer.propose(z)
        optimizer.update(points, z, list(range(6)))
        assert optimizer.mean[0] > old[0]
        assert np.linalg.eigvalsh(optimizer.cov).min() > 0
        assert optimizer.sigma > 0 and (optimizer.scales > 0).all()


def test_iid_never_updates_and_initial_arms_match():
    z = np.random.default_rng(1).normal(size=(6, 6))
    for arm in ["cma", "snes", "iid"]:
        np.testing.assert_allclose(Search(arm).propose(z), z)
    opt = Search("iid")
    before = opt.state()
    opt.update(z, z, list(range(6)))
    assert opt.state() == before


def test_result_replays_and_only_selected_member_evs_change():
    result = json.loads((HERE / "results/p112.json").read_bytes())
    for key, value in summarize(result["rows"]).items():
        assert result[key] == value
    assert result["requested"] == 1440
    for row in result["rows"]:
        assert len(row["heldout"]) == 4
        assert len(row["candidates"]) == 18
        for candidate in row["candidates"]:
            for j, mon in enumerate(candidate["team"]):
                source = row["source"]["team"][j]
                if j == row["member"]:
                    assert dict(mon, evs=source["evs"]) == source
                    assert mon["evs"] == decode(candidate["logits"])
                else:
                    assert mon == source


def test_snes_scale_increases_when_large_deviations_rank_first():
    optimizer = Search("snes")
    noise = np.zeros((6, 6))
    noise[:, 0] = [3, -3, 2, -2, 1, -1]
    optimizer.update(optimizer.propose(noise), noise, list(range(6)))
    assert optimizer.scales[0] > 1
    np.testing.assert_allclose(optimizer.scales[1:], 1, atol=1e-15)


def test_published_generation_zero_is_identical_across_arms():
    result = json.loads((HERE / "results/p112.json").read_bytes())
    for group in range(12):
        rows = [r for r in result["rows"] if r["group"] == group]
        assert {r["arm"] for r in rows} == {"cma", "snes", "iid"}
        first = rows[0]
        for row in rows[1:]:
            assert row["source"] == first["source"]
            assert row["member"] == first["member"]
            assert row["candidates"][:6] == first["candidates"][:6]
            assert row["rounds"][0]["scores"] == first["rounds"][0]["scores"]

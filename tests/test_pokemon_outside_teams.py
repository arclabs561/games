"""Finished teams judged by a network from outside: the same battles for all, and an error that counts runs and foes."""

import numpy as np
import pytest

from pokemon.evolve import outside_teams as judge


def team(name):
    return [dict(species=f"{name}-{i}", moves=["a", "b", "c", "d"]) for i in range(6)]


def asked():
    groups = {g: [team(f"{g}{t}") for t in range(8)] for g in ("x", "y")}
    return judge.jobs(groups, [team(f"foe{i}") for i in range(16)], "rules")


def side(row, own):
    """The group's team or its foe's, wherever it sits."""
    r = row["request"]
    return next(t for t in (r["team"], r["rival"]) if t[0]["species"].startswith("foe") != own)


def test_all_groups_meet_the_same_foe_with_the_same_luck_from_the_same_seat():
    rows = asked()
    x, y = ({r["job"][3]: r for r in rows if r["job"][0] == g} for g in ("x", "y"))
    assert len(x) == len(y) == 32
    for k in x:
        a, b = x[k]["request"], y[k]["request"]
        assert side(x[k], False) == side(y[k], False)
        assert all(a[f] == b[f] for f in ("seed", "aiSeed", "rivalAiSeed"))
        assert (a["team"][0]["species"][0] == "x") == (b["team"][0]["species"][0] == "y")


def test_every_foe_is_met_by_two_teams_from_one_seat_and_every_team_plays_alike():
    rows = [r for r in asked() if r["job"][0] == "x"]
    for foe in {side(r, False)[0]["species"] for r in rows}:
        mine = [r for r in rows if side(r, False)[0]["species"] == foe]
        assert len({side(r, True)[0]["species"] for r in mine}) == len(mine) == 2
        assert len({r["request"]["team"][0]["species"][0] == "x" for r in mine}) == 1
    first = [r for r in rows if r["request"]["team"][0]["species"][0] == "x"]
    assert len(first) == 16
    count = [sum(side(r, True)[0]["species"] == f"x{t}-0" for r in rows) for t in range(8)]
    assert count == [4] * 8


def test_a_group_that_always_wins_has_all_the_points_from_either_seat():
    rows = [
        dict(job=r["job"], won=float(r["request"]["team"][0]["species"][0] == "x"))
        for r in asked()
        if r["job"][0] == "x"
    ]
    assert judge.wins(rows)["x"].tolist() == [100] * 16
    with pytest.raises(AssertionError, match="Unfinished"):
        judge.wins(rows[:-2] + rows[-1:])


def test_a_foe_that_all_runs_share_does_not_count_as_certainty():
    # All runs agree, but the gain comes from half of the foes: other foes could give another gain.
    old = {f"old{i}": np.zeros(4) for i in range(3)}
    new = {f"new{i}": np.array([0.0, 0, 20, 20]) for i in range(3)}
    r = judge.gain(old | new, list(old), list(new), paired=True)
    assert r["gain"] == 10 and r["runs"] == 0
    assert r["error"] == pytest.approx((400 / 3) ** 0.5 / 2)


def test_pairing_removes_what_the_starts_have_in_common():
    old = {f"old{i}": np.full(4, 10.0 * i) for i in range(3)}
    new = {f"new{i}": np.full(4, 10.0 * i + 5) for i in range(3)}
    alike, apart = (judge.gain(old | new, list(old), list(new), paired=p) for p in (True, False))
    assert alike["gain"] == apart["gain"] == 5 and alike["error"] == 0
    assert apart["error"] == pytest.approx((2 * 100 / 3) ** 0.5)


def test_the_luck_of_single_battles_counts_once():
    # Nothing but luck, 40 points a cell. The mean of 8 runs with 98 foes then errs by 40 / sqrt(8 * 98), and a difference of two such by sqrt(2) as much.
    rng, true = np.random.default_rng(1), 40 / (8 * 98) ** 0.5
    seen: dict = {True: [], False: []}
    for _ in range(200):
        share = {f"{a}{i}": rng.normal(0, 40, 98) for a in ("old", "new") for i in range(8)}
        for paired, some in seen.items():
            r = judge.gain(share, [f"old{i}" for i in range(8)], [f"new{i}" for i in range(8)], paired=paired)  # fmt: skip
            some.append(r["error"] ** 2)
    for some in seen.values():
        # The larger of the two spreads is the least that is told, so luck alone still counts a little too much.
        assert 1.0 < np.mean(some) ** 0.5 / (2**0.5 * true) < 1.2

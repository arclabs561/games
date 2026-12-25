"""Runner invariants for both P101 screening budgets and the frozen final test."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from pokemon import p101


def test_streak_counts_failure_and_caps():
    win = dict(winner="p1", capped=False)
    capped = dict(win, capped=True)
    assert p101.streak([win] * 70) == 70
    assert p101.streak([win] * 8 + [capped]) == 8
    assert p101.streak([dict(win, winner="")]) == 0
    with pytest.raises(ValueError):
        p101.streak([win, capped, win])
    with pytest.raises(ValueError):
        p101.streak([win])


def test_budget_and_shared_panels(tmp_path):
    calls = []

    class Simulator:
        def streak(self, team, opponents, player):
            calls.append((team, opponents[0], player))
            return [dict(winner="p2", capped=False)]

    with ThreadPoolExecutor(1) as executor:
        store = p101.Matches(
            tmp_path, SimpleNamespace(check=lambda: None), [Simulator()], executor, "engine"
        )
        rows: list[dict] = [
            dict(run=1, arm=a, candidates=[{"team": j} for j in range(16)], rounds=[])
            for a in p101.ARMS
        ]
        p101.update(
            store, rows, {1: [[i] * 70 for i in range(5)]}, [list(range(16)) for _ in rows], 0
        )
        assert store.requested == 3 * (32 + 8)
        assert len(store.jobs) == len(calls) == len(set(calls))
        assert all(player == "local:p70" for _, _, player in calls)
        for row in rows:
            stages = row["rounds"][0]["stages"]
            assert sum(len(s["ids"]) * s["count"] for s in stages) == 8
            assert len(stages) == (2 if row["arm"] == "refined" else 1)
        n = len(calls)
        store.batch([(0, [0] * 70, "p70"), (0, [0] * 70, "search")])
        assert len(calls) == n + 1
        assert calls[-1] == (0, 0, "search")
        path = next(tmp_path.glob("*.json"))
        for f in tmp_path.glob("*.json"):
            f.write_text(path.read_text().replace("p2", "p1"))
        with pytest.raises(ValueError, match="cached"):
            store.batch([(0, [0] * 70, "p70")])

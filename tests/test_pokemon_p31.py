import random

import numpy as np

from pokemon import p31
from pokemon.p24 import starting_teams
from pokemon.p31_gp import kernels, posterior, propose


def test_posterior_against_dense_inverse():
    ref, teams = starting_teams()
    graphs = kernels([ref, ref[::-1], *teams])
    for g in graphs:
        assert np.linalg.eigvalsh(g).min() > -1e-10
        np.testing.assert_allclose(np.diag(g), 1)
    seen = [1, 3, 5]
    scores = np.array([18.0, 23.0, 31.0])
    mu, sd, h = posterior(graphs, seen, scores)
    k = graphs[h]
    inv = np.linalg.inv(k[seen][:, seen] + np.eye(3) * 0.5)
    np.testing.assert_allclose(mu, scores.mean() + k[:, seen] @ inv @ (scores - scores.mean()))
    np.testing.assert_allclose(sd**2, scores.var() * np.diag(k - k[:, seen] @ inv @ k[seen]))


def test_diverse_batch_and_no_replacement():
    graph = np.eye(20)
    chosen, _ = propose("gp", random.Random(0), [graph], [0, 1], [10, 18], 20)
    assert len({i // 4 for i in chosen}) == 4
    assert not {0, 1}.intersection(chosen)


def test_budget_short_paths_and_extra_schedules(monkeypatch, tmp_path):
    calls = []

    def fake(_, request):
        # Discovery lasts ten battles. All shortlist entries immediately lose.
        n = min(10 if request["ladder"][0] < 2 else 1, len(request["ladder"]))
        calls.append(n)
        return [
            dict(
                winner="p1" if i < 9 and request["ladder"][0] < 2 else "p2",
                commands=["move 1"],
                capped=False,
            )
            for i in range(n)
        ]

    monkeypatch.setattr(p31, "ask", fake)
    monkeypatch.setattr(p31, "ladder", lambda tower, j, prefix: [j] * 70)
    r = p31.search(
        1, "random", list(range(512)), [[i] * 70 for i in range(42)], None, None, tmp_path
    )
    assert sum(calls) == 6500
    assert len(r["rounds"]) == 375 and len(r["seen"]) == 250


def test_shared_path_keeps_full_charge_and_separates_panel_keys():
    cache = p31.SharedPaths()
    calls = []

    def play():
        calls.append(1)
        return ["first", "loss"]

    assert sum(len(cache.resolve(k, play)) for k in [(1, 0), (1, 0), (1, 1), (2, 0)]) == 8
    assert len(calls) == 3


def test_recorded_paired_scores():
    import json

    data = json.loads((p31.HERE / "results/p31.json").read_bytes())
    rows = data["rows"]
    assert len(rows) == 61 and all(len(r["lengths"]) == 64 for r in rows)
    assert p31.summarize(rows) == data["primary"]
    assert sum(r["battles"] for r in rows) == 390000
    assert data["games"] == data["audit"]["games"] == 390000 + sum(r["testGames"] for r in rows)
    for seed in p31.SEEDS:
        trio = rows[(seed - 1) * 3 : seed * 3]
        assert [r["arm"] for r in trio] == list(p31.ARMS)
        assert all(
            r["seed"] == seed and r["initial"] == trio[0]["initial"] and r["battles"] == 6500
            for r in trio
        )
        assert len({tuple(r["seen"]) for r in trio}) == 3

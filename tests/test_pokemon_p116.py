"""Archive selection and held-out metrics use fixed practice choices."""

from pokemon import p116, p116_ops


def candidate(i, moves):
    return {
        "team": [
            {
                "species": str(i),
                "moves": moves,
                "item": "",
                "nature": "Hardy",
                "ability": "",
                "evs": {},
                "ivs": {},
            }
        ]
    }


def test_cells_cover_fixed_strategy_axes():
    builds = [
        candidate(i, moves)
        for i, moves in enumerate((["Tackle"], ["Calm Mind"], ["Rest"], ["Rest", "Calm Mind"]))
    ]
    assert [p116_ops.cell(c) for c in builds] == [0, 1, 2, 3]


def test_archive_preserves_cell_elites_over_weaker_duplicates(monkeypatch):
    monkeypatch.setattr(p116_ops, "identity", lambda team: tuple(m["species"] for m in team))
    builds = [
        candidate(0, ["Tackle"]),
        candidate(1, ["Rest"]),
        candidate(2, ["Calm Mind"]),
        candidate(3, ["Rest", "Calm Mind"]),
        candidate(4, ["Tackle"]),
        candidate(5, ["Tackle"]),
    ]
    scores = {str(i): [value, value] for i, value in enumerate((10, 3, 2, 1, 20, 15))}
    archive = p116_ops.retain(list(range(6)), builds, scores, "map_elites", "test")
    global_ids = p116_ops.retain(list(range(6)), builds, scores, "global", "test")
    assert set(archive) == {1, 2, 3, 4}
    assert set(global_ids) == {0, 1, 4, 5}
    assert p116_ops.retain(archive + [0], builds, scores, "map_elites", "test") == archive


def test_empty_cells_and_test_max_do_not_change_frozen_selection():
    frozen = dict(ids=[0, 1], best=0, representatives={"0": 0}, padded=[0, 1, 0, 0])
    result = p116_ops.metrics(frozen, {"0": [4, 6], "1": [70, 70]})
    assert result == dict(qd=1.25, coverage=1, occupied_quality=5, repertoire_quality=37.5, best=5)


def test_cluster_interval_uses_twelve_searches():
    result = p116.interval([2] * 12)
    assert result["mean"] == 2
    assert result["interval"] == [2, 2]
    assert result["sd"] == 0

import numpy as np

from pokemon.p38 import compare, orders, paired, pick


def test_matchup_swaps_and_constant_contrast():
    assert orders([1, 2, 3]) == [[1, 2, 3], [2, 1, 3], [3, 2, 1]]
    y = np.array([[[0, 1, 0, 1], [1, 0, 1, 0]]] * 4)
    indices = np.array([[1, 0, 1, 0]] * 4)
    assert pick(y, indices).sum() == 16
    result = compare(y, 1 - indices, indices)
    assert result["interval"] == [1, 1] and result["gained"] == 16
    assert paired(np.tile([1, 0, -1, 0], (4, 1)), 4)["interval"] == [0, 0]


def test_scouting_and_fixed_order_recounts():
    import json

    from pokemon.overnight import HERE
    from pokemon.p36 import family
    from pokemon.p38_audit import recount

    data = json.loads((HERE / "results/p38.json").read_bytes())
    recount(data)
    assert len(set(map(family, data["teams"]))) == 256
    assert len(data["foes"]) == 128
    assert all(e["ladder"] and e["trainer"] != 1022 for e in data["foes"])
    assert data["games"] == 98304 + np.minimum(70, np.array(data["lengths"]) + 1).sum()
    assert np.array(data["wins"]).shape == (64, 4, 3, 128)
    assert (
        sum(y - x for x, y in data["primary"]["rounds"])
        == data["primary"]["gained"] - data["primary"]["lost"]
    )


def test_resampling_splits_tied_firsts():
    from pokemon.p39_analysis import stability

    a, b = stability([[[7, 7], [7, 7], [5, 5]], [[1, 1], [9, 9], [3, 3]]])
    assert a["shares"] == [0.5, 0.5, 0] and a["ties"] == 10000
    assert b["shares"] == [0, 1, 0] and b["ties"] == 0


def test_changed_picks_have_fresh_paired_results():
    import json

    from pokemon.overnight import HERE
    from pokemon.p39 import changes, jobs

    d = json.loads((HERE / "results/p38.json").read_bytes())
    r = json.loads((HERE / "results/p39.json").read_bytes())
    pairs = changes(d)
    assert len(pairs) == len(r["cases"]) == 3022
    for (i, j, _, _), case in zip(pairs, r["cases"], strict=True):
        assert case[:2] == [i, j] and sum(case[4:7]) == 16
        assert case[6] - case[4] == case[8] - case[7]
    assert [sum(row) for row in r["transition"]] == [374 * 16, 2126 * 16, 522 * 16]
    assert np.isclose(sum(c[8] - c[7] for c in r["cases"]) / 16 / 8192, r["primary"]["difference"])
    assert sum(r["votes"]) == 8192
    assert sum(x["total"] for x in r["groups"]) == 8192
    batch = list(jobs(d, pairs[0]))
    assert len({g["seed"] for g in batch}) == 16
    for x, y in zip(batch[::2], batch[1::2], strict=True):
        assert x.pop("team") != y.pop("team") and x == y

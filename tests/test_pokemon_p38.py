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

import numpy as np

from pokemon.p24 import starting_teams
from pokemon.p35 import choose, expected
from pokemon.p35_model import MODES, Design


def test_paired_interaction_gradients_and_reserve_symmetry():
    ref, others = starting_teams()
    t = [ref, [ref[0], ref[2], ref[1]], others[0]]
    types = {m["species"]: ["Normal"] for team in t for m in team}
    d = Design(t, t, types, [(0, 2, 2), (1, 2, 2), (2, 1, 4), (0, 0, 0)])
    rng = np.random.default_rng(2)
    for mode in MODES:
        w = rng.normal(size=d.count(mode)) * 0.02
        probs = d.compute(w, mode)
        np.testing.assert_allclose(probs[0], probs[1])
        y = np.array([1, 0, 1, 1])
        _, grad = d.compute(w, mode, y)
        for _ in range(3):
            step = rng.normal(size=len(w)) * 1e-6
            diff = (d.compute(w + step, mode, y)[0] - d.compute(w - step, mode, y)[0]) / 2
            np.testing.assert_allclose(step @ grad, diff, atol=1e-9)


def test_prediction_stops_at_first_loss_and_uses_disjoint_groups():
    p = np.array([[[0.5, 0.5, 1.0], [1.0, 0.0, 1.0]]])
    assert expected(p).tolist() == [1.0]
    assert choose(np.arange(128)) == list(range(7, 128, 8))
    assert choose(np.zeros(128)) == list(range(0, 128, 8))


def test_frozen_disagreements_are_distinct_and_scored_in_pairs():
    import json

    from pokemon.overnight import HERE
    from pokemon.p18 import spread
    from pokemon.p36 import family

    a, b = [json.loads((HERE / f"results/p{k}.json").read_bytes()) for k in (35, 36)]
    first = {family(r["team"]) for r in a["rows"]}
    second = {family(t) for pick in b["picks"] for t in pick["teams"]}
    assert len(first) == len(second) == 128 and first.isdisjoint(second)
    for i, p in enumerate(b["picks"]):
        assert p["chosen"]["additive"] != p["chosen"]["both"]
        for j, k in enumerate(["additive", "both"]):
            assert b["rows"][2 * i + j]["team"] == p["teams"][np.argmax(p["scores"][k])]
    for d in (a, b):
        lengths = np.array([r["lengths"] for r in d["rows"]])
        if d is a:
            for m, r in a["frozen"].items():
                assert choose(np.array(r["predictions"])) == r["chosen"]
                assert lengths[r["chosen"]].mean() == a["metrics"][m]["mean"]
            delta = (
                lengths[a["frozen"]["both"]["chosen"]] - lengths[a["frozen"]["additive"]["chosen"]]
            )
        else:
            delta = lengths[1::2] - lengths[::2]
        assert all(d["primary"][k] == v for k, v in spread(delta).items())

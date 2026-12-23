import numpy as np
from sklearn.neural_network import MLPRegressor

from pokemon.p60 import combine, panel


def test_panel_reverses_identical_matchup(monkeypatch):
    import pokemon.p60 as module

    pool = [dict(species=n, item="") for n in ["A", "B", "C", "D"]]
    monkeypatch.setattr(module, "ask", lambda *_: pool)
    rows = panel(None, 20)
    assert len(rows) == 512
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["reverse"] is False and b["reverse"] is True
        assert {k: v for k, v in a.items() if k != "reverse"} == {
            k: v for k, v in b.items() if k != "reverse"
        }


def test_combination_matches_regressor_up_to_action_constant():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 4))
    y = rng.normal(size=30)
    m = MLPRegressor(
        hidden_layer_sizes=(3,), activation="tanh", solver="lbfgs", max_iter=20, random_state=0
    ).fit(x, y)
    a = dict(w=[[0] * 4], b=[0], v=[0])
    c = combine(a, m)
    z = np.tanh(x @ np.array(c["w"]).T + c["b"]) @ np.array(c["v"])
    np.testing.assert_allclose(z + m.intercepts_[1][0], m.predict(x), atol=1e-12)

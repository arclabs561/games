import pytest

from pokemon.p18_model import Model, features, token


def team(*names):
    return [
        dict(species=n, item="", moves=["Surf"], evs={"hp": 252}, ivs={"hp": 15}) for n in names
    ]


def test_unseen_features_and_repeated_panel_uncertainty():
    t = team("A", "B", "C")
    foe = team("X", "Y", "Z")
    m = Model()
    assert m.score([(t, [])], [foe])[0][0] == 0.5
    m.fit([(t, [], foe, 1)] * 30)
    known = m.score([(t, [])], [foe])[0]
    assert known[0] > 0.9
    assert m.score([(t, [])], [foe] * 20)[0] == pytest.approx(known)
    assert m.score([(team("D", "E", "F"), [])], [foe])[0][1] > known[1]
    e = m.explain(t, [], [foe])
    assert e["raw_mean"] == pytest.approx(0.5 + sum(e["parts"].values()))
    m.fit([])
    assert m.score([(t, [])], [foe])[0][0] == 0.5


def test_conditional_interactions_and_order():
    t = team("A", "B", "C")
    m = Model()
    m.coefficients["pair/" + token(["A", "C"])] = 2
    assert m.links(t) == (0, 2)
    assert features(t) != features(t[::-1])
    assert m.explain(t, [], [])["pair"] == 2
    with pytest.raises(ValueError):
        m.fit([(t, [], [], 3)])

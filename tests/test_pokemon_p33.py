import numpy as np
from sklearn.feature_extraction import DictVectorizer

from pokemon.p24 import starting_teams
from pokemon.p33 import features, fit, nearest


def test_embeddings_reconstruct_prediction_and_keep_order():
    ref, others = starting_teams()
    teams = [ref, ref[::-1], *others]
    vec = DictVectorizer()
    x = vec.fit_transform([features(t) for t in teams])
    assert (x[0] != x[1]).nnz > 0
    _, projection, model = fit(x, np.arange(len(teams), dtype=float))
    np.testing.assert_allclose(
        model.predict(x @ projection), (x @ projection) @ model.coef_ + model.intercept_
    )
    assert projection.shape[1] == 8


def test_neighbors_exclude_self():
    rows = nearest(["a", "b", "c"], [[1, 0], [1, 0.1], [-1, 0]])
    assert rows[0]["neighbors"][0]["name"] == "b"
    assert all(n["name"] != row["name"] for row in rows for n in row["neighbors"][:2])

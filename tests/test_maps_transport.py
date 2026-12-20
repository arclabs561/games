"""Check exact-basis transport against an independent linear optimizer."""

import json

import numpy as np
from scipy.optimize import linprog

from maps import spines, transport


def test_transport_matches_linear_program():
    rng = np.random.default_rng(92)
    centers = rng.normal(size=(40, 3, 3))
    counts = rng.multinomial(768, [0.2, 0.3, 0.5], size=40)
    counts[:4] = [[768, 0, 0], [0, 768, 0], [384, 384, 0], [256, 256, 256]]
    centers[2:4] = 0
    pairs = np.array([(i, j) for i in range(40) for j in range(i, min(i + 5, 40))])
    actual = transport.costs(centers, counts, pairs)
    constraints = np.zeros((6, 9))
    for i in range(3):
        constraints[i, i * 3 : i * 3 + 3] = 1
        constraints[i + 3, i::3] = 1
    expected = []
    for i, j in pairs:
        distance = np.sqrt(((centers[i, :, None] - centers[j, None, :]) ** 2).sum(-1))
        solved = linprog(
            distance.ravel(),
            A_eq=constraints,
            b_eq=np.concatenate((counts[i], counts[j])) / 768,
            bounds=(0, None),
            method="highs",
        )
        assert solved.success
        expected.append(solved.fun)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual, transport.costs(centers, counts, pairs[:, ::-1]), atol=1e-12)


def test_committed_transport_result_and_identical_sampling():
    result = transport.result()
    assert result == json.loads(transport.OUT.read_text())
    baseline = json.loads(spines.OUT.read_text())["analysis"]
    for method in ("mean", "palette"):
        assert result["conflicts"][method] == baseline["conflicts"][method]

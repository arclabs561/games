"""Integrate tied original ranks by enumerating every order on tiny maps."""

from itertools import permutations, product

import numpy as np
import pytest

from maps import colors, data, ranks, study


def orders(row, omit):
    groups = {}
    for j, d in enumerate(row):
        if j != omit:
            groups.setdefault(d, []).append(j)
    for pieces in product(*(permutations(g) for _, g in sorted(groups.items()))):
        yield {j: r for r, j in enumerate(sum((list(p) for p in pieces), []), 1)}


def enumerated(data_dist, map_dist, k):
    totals = np.zeros(4)
    for i in range(len(data_dist)):
        observed = []
        for original in orders(data_dist[i], i):
            penalties = []
            for mapped in orders(map_dist[i], i):
                penalties.append(
                    [
                        sum(max(original[j] - k, 0) for j in original if mapped[j] <= k),
                        sum(max(mapped[j] - k, 0) for j in original if original[j] <= k),
                    ]
                )
            observed.append([*np.min(penalties, axis=0), *np.max(penalties, axis=0)])
        totals += np.mean(observed, axis=0)
    n = len(data_dist)
    return 1 - 2 * totals / (n * k * (2 * n - 3 * k - 1))


@pytest.mark.parametrize("seed", range(4))
def test_both_ties_match_all_orderings(seed):
    rng = np.random.default_rng(seed)
    matrices = []
    for _ in range(2):
        x = rng.integers(1, 4, (6, 6))
        x = np.tril(x, -1) + np.tril(x, -1).T
        matrices.append(x.astype(float))
    for k in (1, 2):
        expected = enumerated(*matrices, k)
        scores = ranks.trust_continuity(*matrices, [k])
        actual = [
            scores[key][0] for key in ("trust_best", "cont_best", "trust_worst", "cont_worst")
        ]
        assert actual == pytest.approx(expected, abs=1e-14)


def test_every_original_neighbor_ties():
    original = np.ones((6, 6)) - np.eye(6)
    mapped = ranks.line_distances([1, 4, 5, 0, 3, 2])
    for k in (1, 2):
        scores = ranks.trust_continuity(original, mapped, [k])
        expected = enumerated(original, mapped, k)
        assert [
            scores[key][0] for key in ("trust_best", "cont_best", "trust_worst", "cont_worst")
        ] == pytest.approx(expected)


def test_fractional_precision_and_recall():
    # Among four equally near original neighbors, each has probability 2/4 of
    # being relevant. Selecting one, two or three finds 1/2, 1 or 3/2 on average.
    original = np.ones((5, 5)) - np.eye(5)
    mapped = ranks.line_distances([1, 4, 0, 3, 2])
    precision, recall = ranks.precision_recall(original, mapped, 2, [1, 2, 3])
    assert precision == [0.5, 0.5, 0.5]
    assert recall == [0.25, 0.5, 0.75]


def test_saved_pokemon_scores_ignore_row_order():
    original = colors.distances(data.pokemon()[1])
    mapped = colors.distances(study.stored_maps()["pokemon/t-SNE"])
    scores = ranks.trust_continuity(original, mapped, [5, 10, 20])
    for seed in range(3):
        p = np.random.default_rng(seed).permutation(len(original))
        indices = np.ix_(p, p)
        permuted = ranks.trust_continuity(original[indices], mapped[indices], [5, 10, 20])
        for key in scores:
            assert scores[key] == pytest.approx(permuted[key], abs=1e-14)
        for actual, expected in zip(
            ranks.precision_recall(original[indices], mapped[indices], 10, [5, 10, 20]),
            ranks.precision_recall(original, mapped, 10, [5, 10, 20]),
            strict=True,
        ):
            assert actual == pytest.approx(expected, abs=1e-14)

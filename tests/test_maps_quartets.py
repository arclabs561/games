"""Scalar enumeration of all 24 permutations checks the streamed 12-path scores."""

import json
import math
from itertools import combinations, permutations

import numpy as np
import pytest

from maps import colors, data, quartets


def test_opening_choices_are_globally_optimal_with_different_objectives():
    labels = ["powderblue", "slateblue", "slategray", "sienna"]
    lab = colors.oklab([colors.css_colors()[c] for c in labels])
    d = colors.distances(lab)
    assert [round(float(d[i, j]), 4) for i, j in combinations(range(4), 2)] == [
        0.3724,
        0.2847,
        0.3850,
        0.1557,
        0.2490,
        0.1584,
    ]
    a, b, c = brute(np.rint(d * quartets.SCALE).astype(np.int64), range(4))
    assert (a, b, c) == (686478028, 284679982, 372424895)


def test_extreme_books_break_the_tie_by_the_price_of_rearranging():
    names, palette = data.css_shelf()
    matrix = np.rint(colors.distances(colors.oklab(palette)) * quartets.SCALE).astype(np.int64)
    record = json.loads(quartets.OUT.read_text())["largest_regret"]
    base = ["black", "slategray", "fuchsia"]
    matches = {}
    for green in names:
        if green in base:
            continue
        ids = [names.index(n) for n in base + [green]]
        optimum, best_jump, worst = brute(matrix, ids)
        if worst - best_jump == record["regret_units"]:
            smooth = min(
                sum(lengths)
                for order in permutations(ids)
                if max(
                    lengths := [int(matrix[i, j]) for i, j in zip(order, order[1:], strict=False)]
                )
                == best_jump
            )
            matches[green] = smooth - optimum
    assert len(matches) == record["quartets_tied"] == 4
    assert set(matches) == {"greenyellow", "limegreen", "mediumspringgreen", "springgreen"}
    assert min(matches, key=lambda k: matches[k]) == "greenyellow"
    assert matches["greenyellow"] == 3107939


def brute(distances, group):
    paths = []
    for order in permutations(group):
        steps = [int(distances[a, b]) for a, b in zip(order, order[1:], strict=False)]
        paths.append((sum(steps), max(steps)))
    total = min(row[0] for row in paths)
    return total, min(row[1] for row in paths), min(row[1] for row in paths if row[0] == total)


@pytest.mark.parametrize("seed", range(4))
def test_batched_scores_and_distribution_match_all_24_permutations(seed):
    # Small integer lengths deliberately produce tied total and bottleneck scores.
    rng = np.random.default_rng(seed)
    raw = rng.integers(1, 10, size=(8, 8), dtype=np.int64)
    distances = (raw + raw.T) * 10_000_000
    np.fill_diagonal(distances, 0)
    groups = list(combinations(range(8), 4))
    expected = np.array([brute(distances, group) for group in groups])
    np.testing.assert_array_equal(
        np.stack(quartets.scores(distances, np.array(groups)), axis=1), expected
    )
    regret = expected[:, 2] - expected[:, 1]
    histogram = [
        sum(r == 0 for r in regret),
        sum(0 < r <= 25_000_000 for r in regret),
        sum(25_000_000 < r <= 50_000_000 for r in regret),
        sum(50_000_000 < r <= 100_000_000 for r in regret),
        sum(r > 100_000_000 for r in regret),
    ]
    for batch_size in (1, 11, 100):
        result = quartets.enumerate_quartets(distances, batch_size)
        assert result["quartets"] == math.comb(8, 4)
        assert list(result["histogram"].values()) == histogram
        assert result["regret_sum_units"] == sum(regret)
        for key, values in (("regret", regret), ("bottleneck", expected[:, 1])):
            maximum = result["maxima"][key]
            assert maximum["units"] == max(values)
            assert maximum["count"] == sum(v == max(values) for v in values)
            assert tuple(maximum["indices"]) == next(
                group for group, v in zip(groups, values, strict=True) if v == max(values)
            )


def test_rounding_and_named_extremes_from_independent_scalar_distances():
    saved = json.loads(quartets.OUT.read_text())
    names, palette = data.css_shelf()
    points = colors.oklab(palette)
    # Built-in round and scalar math.dist independently check the integer metric.
    distances = np.array(
        [[round(math.dist(a, b) * 10**9) for b in points] for a in points], dtype=np.int64
    )
    np.testing.assert_array_equal(
        distances, np.rint(colors.distances(points) * quartets.SCALE).astype(np.int64)
    )
    assert saved["quartets"] == math.comb(len(names), 4) == 14_891_626
    assert len(quartets.PATHS) == saved["paths_per_quartet"] == 12
    assert {min(p, p[::-1]) for p in permutations(range(4))} == set(quartets.PATHS)
    for key in ("largest_regret", "largest_bottleneck"):
        witness = saved[key]
        indices = [names.index(name) for name in witness["names"]]
        total, best, total_worst = brute(distances, indices)
        assert witness["regret_units"] == total_worst - best
        assert witness["regret"] == (total_worst - best) / 10**9
        candidates = []
        for order in permutations(indices):
            steps = [int(distances[a, b]) for a, b in zip(order, order[1:], strict=False)]
            candidates.append((sum(steps), max(steps), order, steps))
        for label, selection in [
            ("minimum_total", lambda row: row[:3]),
            ("minimum_bottleneck", lambda row: (row[1], row[0], row[2])),
        ]:
            chosen = min(candidates, key=selection)
            row = witness[label]
            assert row["order"] == [names[i] for i in chosen[2]]
            assert row["palette"] == [palette[i] for i in chosen[2]]
            assert row["steps_units"] == chosen[3]
            assert row["steps"] == [s / 10**9 for s in chosen[3]]
            assert row["total_units"] == chosen[0]
            assert row["worst_units"] == chosen[1]
            assert row["total"] == chosen[0] / 10**9
            assert row["worst"] == chosen[1] / 10**9
        assert witness["minimum_total"]["total_units"] == total
        assert witness["minimum_bottleneck"]["worst_units"] == best
    assert saved["largest_regret"]["regret_units"] == 178_924_196
    assert saved["largest_bottleneck"]["minimum_bottleneck"]["worst_units"] == 992_823_419
    assert sum(row["count"] for row in saved["regret_histogram"]) == saved["quartets"]
    assert (
        saved["conflicts"]
        == sum(row["count"] for row in saved["regret_histogram"][1:])
        == 1_015_926
    )


def test_complete_distribution_reproduces():
    assert quartets.results() == json.loads(quartets.OUT.read_text())

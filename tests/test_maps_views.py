"""Check projection scores against direct pair counts and independent linear algebra."""

import json
import math
from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from maps import colors, data, som, views


@pytest.fixture(scope="module")
def saved():
    return json.loads(views.RESULT.read_text())


def information(a, b):
    """Empirical entropy identity, independently of the module's contingency array."""

    def entropy(values):
        n = len(values)
        return -sum((k / n) * math.log2(k / n) for k in Counter(values).values())

    return entropy(a) + entropy(b) - entropy(list(zip(a, b, strict=True)))


def distance_matrix(x):
    return np.array([[math.dist(a, b) for b in x] for a in x])


def labels(values, count):
    cuts = np.quantile(values, np.arange(1, count) / count)
    return [sum(value > cut for cut in cuts) for value in values]


def test_four_books_can_reverse_every_adjacency_without_losing_information():
    pairs = list(combinations("ABCD", 2))
    original = np.array([int(abs("ABCD".index(a) - "ABCD".index(b)) == 1) for a, b in pairs])
    changed = np.array([int(abs("CADB".index(a) - "CADB".index(b)) == 1) for a, b in pairs])
    assert original.sum() == changed.sum() == 3
    np.testing.assert_array_equal(changed, 1 - original)
    assert information(original, original) == information(original, changed) == 1
    assert views.bits(original, original, 2) == views.bits(original, changed, 2) == 1
    assert views.correlation(original, changed) == -1


def test_bands_keep_equal_distances_together():
    values = np.array([0, 0, 0, 0, 1, 2, 2, 3])
    assert views.bands(values, 4).tolist() == labels(values, 4)


def test_indigo_has_five_different_neighbors(saved):
    from maps import color_difference

    names, palette = data.css_shelf()
    rgb = colors.hex_to_rgb(palette)
    lab = color_difference.lab_d65(palette)
    linear = colors.srgb_to_linear(rgb)
    x = colors.oklab(palette)
    formulas = {
        "sRGB": lambda i, j: math.dist(np.rint(255 * rgb[i]), np.rint(255 * rgb[j])),
        "Linear RGB": lambda i, j: math.dist(linear[i], linear[j]),
        "CIELAB": lambda i, j: math.dist(lab[i], lab[j]),
        "CIEDE2000": lambda i, j: color_difference.ciede2000(lab[i], lab[j]),
        "Oklab": lambda i, j: math.dist(x[i], x[j]),
    }
    for label, measure in formulas.items():
        agree = 0
        for i, query in enumerate(names):
            ranked = sorted((measure(i, j), n) for j, n in enumerate(names) if i != j)
            if query == "indigo":
                row = saved["rulers"][label]
                assert row["indigo"] == ranked[0][1]
                assert row["next"] == ranked[1][1]
                assert row["margin"] == pytest.approx(ranked[1][0] - ranked[0][0], abs=5.1e-8)
            agree += int(measure(i, saved["nearest"][i]) <= ranked[0][0] + 1e-12)
        assert saved["rulers"][label]["agreement"] == agree
    assert [r["indigo"] for r in saved["rulers"].values()] == [
        "purple",
        "darkslateblue",
        "navy",
        "darkblue",
        "midnightblue",
    ]
    assert [r["agreement"] for r in saved["rulers"].values()] == [78, 86, 82, 90, 139]
    y = linear @ np.array([87098 / 409605, 175762 / 245763, 12673 / 175545])
    assert [round(float(y[names.index(n)]), 4) for n in ("lightblue", "pink")] == [0.6371, 0.6327]
    assert [round(float(x[names.index(n), 0]), 4) for n in ("lightblue", "pink")] == [
        0.8562,
        0.8677,
    ]


def test_saved_scores_and_every_named_nearest_rank(saved):
    names, palette = data.css_shelf()
    assert saved["names"] == names and saved["palette"] == palette
    x = colors.oklab(palette)
    original = distance_matrix(x)
    pairs = list(combinations(range(len(x)), 2))
    a = np.array([original[i, j] for i, j in pairs])
    nearest = [
        min((j for j in range(len(x)) if j != i), key=lambda j: original[i, j])
        for i in range(len(x))
    ]
    assert nearest == saved["nearest"]
    assert names[nearest[names.index("black")]] == "midnightblue"
    for row in saved["maps"].values():
        mapped = distance_matrix(row["xy"])
        b = np.array([mapped[i, j] for i, j in pairs])
        # Coordinates are saved to eight decimals; scores to seven.
        assert row["pearson"] == pytest.approx(float(np.corrcoef(a, b)[0, 1]), abs=6e-8)
        for count, key in [(4, "bits"), (8, "eight_bands")]:
            assert row[key] == pytest.approx(
                information(labels(a, count), labels(b, count)), abs=6e-8
            )
        ranks = [
            1 + sum(mapped[i, k] < mapped[i, nearest[i]] for k in range(len(x)) if k != i)
            for i in range(len(x))
        ]
        assert row["ranks"] == ranks
        assert row["first"] == ranks.count(1)
        assert row["top_five"] == sum(r <= 5 for r in ranks)
    assert {key: (row["first"], row["top_five"]) for key, row in saved["maps"].items()} == {
        "pca": (43, 127),
        "tsne": (90, 131),
        "pearson": (39, 115),
        "bits": (44, 120),
    }


def test_pca_projection_and_learning_start_use_leading_axes(saved):
    x = colors.oklab(saved["palette"])
    centered = x - x.mean(axis=0)
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered)
    # Projection distances are invariant to sign and rotation of the plotted axes.
    expected = centered @ axes[:, -2:]
    np.testing.assert_allclose(
        distance_matrix(saved["maps"]["pca"]["xy"]), distance_matrix(expected), atol=2e-8
    )
    grid = som.grid_coords((len(x),))
    weights = som.pca_init(x, grid)
    direction = axes[:, -1]
    projected = (weights - x.mean(axis=0)) @ direction
    residual = weights - x.mean(axis=0) - projected[:, None] * direction
    np.testing.assert_allclose(residual, 0, atol=1e-12)
    assert abs(projected[-1] - projected[0]) == pytest.approx(
        4 * math.sqrt(eigenvalues[-1] / len(x))
    )
    start = som.line_order(som.SOM(grid, weights), x)
    assert saved["learning"][0] == {"step": 0, "palette": [saved["palette"][i] for i in start]}


def test_learning_finishes_on_the_existing_som_shelf(saved):
    prior = json.loads((views.RESULT.parent / "maps.json").read_text())["css"]["1D SOM"]["order"]
    assert [row["step"] for row in saved["learning"]] == [0, 2000, 27800]
    assert saved["learning"][-1]["palette"] == [saved["palette"][i] for i in prior]
    for frame, j, largest in zip(saved["learning"], [40, 5, 0], [0.511, 0.469, 0.322], strict=True):
        assert sorted(frame["palette"]) == sorted(saved["palette"])
        steps = np.linalg.norm(np.diff(colors.oklab(frame["palette"]), axis=0), axis=1)
        assert int(steps.argmax()) == j
        assert round(float(steps[j]), 3) == largest


def test_full_five_seed_search_and_learning_reproduce(saved):
    assert views.study() == saved
    for objective in ("bits", "pearson"):
        row = saved["maps"][objective]
        assert [run["seed"] for run in row["runs"]] == list(range(5))
        winner = max(row["runs"], key=lambda run: run[objective])
        assert row["seed"] == winner["seed"]
        assert row[objective] >= saved["maps"]["pca"][objective]
        for key, value in winner.items():
            assert row[key] == value


def test_two_grid_scores_and_four_band_agreement(saved):
    from maps.study import color_map

    grid, _ = color_map()
    test = np.random.default_rng(2).random((1000, 3))
    for row in saved["grid"]:
        distances = np.linalg.norm(test[:, None, :] - grid.history[row["step"]], axis=2)
        a, b = np.argsort(distances, axis=1, kind="stable")[:, :2].T
        assert row["mean"] == round(float(distances.min(1).mean()), 6)
        assert row["adjacent"] == int((abs(grid.grid[a] - grid.grid[b]).sum(1) == 1).sum())
    assert [row["adjacent"] for row in saved["grid"]] == [9, 983, 879]
    assert [round(row["mean"], 3) for row in saved["grid"]] == [0.084, 0.341, 0.092]
    pairs = list(combinations(range(400), 2))
    assert (
        sum(abs(grid.grid[i] - grid.grid[j]).sum() == 1 for i, j in pairs)
        == len(pairs) // 105
        == 760
    )
    i, j = np.triu_indices(139, 1)
    x = distance_matrix(colors.oklab(saved["palette"]))[i, j]
    y = distance_matrix(saved["maps"]["bits"]["xy"])[i, j]
    assert (
        sum(a == b for a, b in zip(labels(x, 4), labels(y, 4), strict=True))
        == saved["maps"]["bits"]["same_band"]
        == 7808
    )


def test_chapter_walkthrough(saved):
    names, palette = data.css_shelf()
    original = distance_matrix(colors.oklab(palette))
    np.fill_diagonal(original, np.inf)
    books = [names.index(c) for c in ("navy", "lightblue", "pink", "maroon")]
    from itertools import permutations

    navy, light, pink, maroon = books
    paths = [
        sum(original[i, j] for i, j in zip(p, p[1:], strict=False))
        for p in permutations(books)
        if p[0] < p[-1]
    ]
    assert len(paths) == 12 and round(min(paths), 3) == 0.940
    assert [
        round(float(original[i, j]), 3)
        for i, j in ((navy, light), (light, pink), (pink, maroon), (navy, maroon), (maroon, light))
    ] == [0.606, 0.118, 0.499, 0.322, 0.521]
    for arrangement, cost in [((0, 1, 2, 3), 1.223), ((0, 3, 1, 2), 0.961), ((0, 3, 2, 1), 0.940)]:
        ordered = [books[k] for k in arrangement]
        assert (
            round(sum(original[i, j] for i, j in zip(ordered, ordered[1:], strict=False)), 3)
            == cost
        )
    assert list(np.argsort(colors.oklab(palette)[books, 0])) == [0, 3, 1, 2]
    for name, start, target, substitute, rank in (
        ("pearson", "yellow", "greenyellow", "lightcyan", 14),
        ("tsne", "plum", "thistle", "violet", 46),
    ):
        mapped = distance_matrix(saved["maps"][name]["xy"])
        np.fill_diagonal(mapped, np.inf)
        i = names.index(start)
        assert names[original[i].argmin()] == target
        assert names[mapped[i].argmin()] == substitute
        assert saved["maps"][name]["ranks"][i] == rank
        if name == "pearson":
            assert names[mapped[i].argsort()[1]] == "honeydew"
            for key, row in saved["yellow"].items():
                j = names.index(key)
                assert row["original"] == round(float(original[i, j]), 5)
                assert row["projected"] == round(float(mapped[i, j]), 5)
        else:
            assert names[original[i].argsort()[1]] == "violet"
            assert [round(float(v), 5) for v in sorted(original[i])[:2]] == [0.08111, 0.08124]
    shelf = json.loads((views.RESULT.parents[2] / "book/assets/shelves.json").read_text())[1]
    order = shelf["names"]
    assert order[:2] == ["black", "maroon"]
    assert order[133:136] == ["indigo", "midnightblue", "navy"]
    before = [original[names.index(order[i]), names.index(order[i + 1])] for i in (0, 133, 134)]
    after = [
        original[names.index(order[i]), names.index(order[j])]
        for i, j in ((0, 134), (134, 1), (133, 135))
    ]
    assert [round(float(v), 3) for v in before + after] == [
        0.407,
        0.101,
        0.054,
        0.322,
        0.269,
        0.137,
    ]
    assert round(sum(before), 3) == 0.562
    assert round(sum(after), 3) == 0.727
    assert round(sum(after) - sum(before), 3) == 0.165


def test_saved_external_maps_are_scored_against_the_same_books():
    base = views.RESULT.parent
    coords = json.loads((base / "projected-colors.json").read_text())
    scores = json.loads((base / "projection-scores.json").read_text())
    assert views.projection_scores() == scores
    names, palette = data.css_shelf()
    assert coords["names"] == names
    original = distance_matrix(colors.oklab(palette))
    i, j = np.triu_indices(len(names), 1)
    nearest = np.argsort(original, axis=1)[:, 1]
    for label, rows in scores.items():
        assert [r["seed"] for r in rows] == list(range(5))
        for run, row in zip(coords["maps"][label], rows, strict=True):
            y = np.array(run["xy"])
            assert y.shape == (139, 2) and np.isfinite(y).all()
            d = distance_matrix(y)
            assert row["pearson"] == pytest.approx(
                np.corrcoef(original[i, j], d[i, j])[0, 1], abs=5.1e-8
            )
            np.fill_diagonal(d, np.inf)
            ranks = 1 + (d < d[np.arange(len(d)), nearest, None]).sum(1)
            assert row["first"] == int((ranks == 1).sum())
            assert row["top_five"] == int((ranks <= 5).sum())
            assert row["thistle_rank_from_plum"] == ranks[names.index("plum")]

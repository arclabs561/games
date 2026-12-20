"""Check the six clusters on the actual covers, with a small direct Ward replay."""

import json
from itertools import combinations, product

import numpy as np
import pytest

from maps import colors, data, sections, som


def test_capacity_assignment_against_all_small_partitions():
    costs = np.array([[0, 3, 5], [0, 1, 2], [0, 2, 1], [7, 0, 3], [9, 1, 0]])
    assigned = sections.fill(costs, 2)
    assert max(np.bincount(assigned)) <= 2

    def score(row):
        return sum(costs[i, j] for i, j in enumerate(row))

    feasible = [row for row in product(range(3), repeat=5) if max(np.bincount(row)) <= 2]
    assert score(assigned) == min(map(score, feasible)) == 1
    with pytest.raises(ValueError, match="fit"):
        sections.fill(costs, 1)


def test_regions_compare_all_adjacent_merges_by_direct_scatter():
    pos = som.grid_coords((3, 4))
    x = np.random.default_rng(17).random((12, 3))
    model = som.SOM(pos, x)
    parts = [[i] for i in range(len(x))]
    while len(parts) > 1:

        def cost(g):
            return float(((x[g] - x[g].mean(0)) ** 2).sum())

        options = [
            (cost(a + b) - cost(a) - cost(b), a, b)
            for a, b in combinations(parts, 2)
            if any(abs(pos[i] - pos[j]).sum() == 1 for i in a for j in b)
        ]
        _, a, b = min(options)
        parts.remove(a)
        parts.remove(b)
        parts.append(sorted(a + b))
        labels = sections.regions(model, len(parts))
        assert sorted(parts) == sorted(
            np.flatnonzero(labels == i).tolist() for i in range(len(parts))
        )


def test_visible_grid_and_book_capacity():
    saved = json.loads(sections.OUT.read_text())
    assert sections.results() == saved
    names, palette = data.css_shelf()
    x = colors.oklab(palette)
    d = colors.distances(x)
    np.fill_diagonal(d, np.inf)
    grid = saved["grid"]
    memberships = np.asarray(grid["labels"])
    assert np.array_equal(np.bincount(grid["cells"], minlength=100), grid["occupancy"])
    assert np.count_nonzero(grid["occupancy"]) == 78
    assert [names[i] for i, c in enumerate(grid["cells"]) if c == 19] == [
        "darkblue",
        "midnightblue",
        "navy",
    ]
    assert grid["cells"][names.index("black")] == 9
    assert [s["step"] for s in saved["stages"]] == [0, 1000, 27800]
    assert saved["stages"][-1]["palette"] == grid["palette"]
    assert saved["stages"][-1]["cells"] == grid["cells"]
    assert [len(set(s["palette"])) for s in saved["stages"]] == [42, 15, 78]
    assert [len(set(s["cells"])) for s in saved["stages"]] == [55, 38, 78]
    assert [s["cells"].count(9) for s in saved["stages"]] == [0, 29, 1]
    assert [names[palette.index(s["palette"][9])] for s in saved["stages"]] == [
        "darkmagenta",
        "gray",
        "midnightblue",
    ]
    assert saved["stages"][1]["palette"].count(colors.css_colors()["rosybrown"]) == 23
    assert [grid["labels"][i] for i in (21, 12, 8, 38, 73, 65)] == list(range(6))
    assert all(grid["occupancy"][i] == 0 for i in (21, 12, 8, 38, 73, 65))
    y = colors.srgb_to_linear(colors.hex_to_rgb(grid["palette"])) @ [0.2126, 0.7152, 0.0722]
    contrast = np.where(grid["dark"], 1.05 / (y + 0.05), (y + 0.05) / 0.05)
    assert contrast.min() > 4.5
    for key, kept, excess, largest in [
        ("som", 126, 23, 39),
        ("kmeans", 130, 22, 42),
        ("complete", 133, 36, 51),
        ("ward", 136, 21, 44),
        ("capacity", 123, 0, 24),
    ]:
        row = saved[key]
        assert sorted(sum(row["members"], [])) == names
        assert row["sizes"] == list(map(len, row["members"]))
        assert len(row["sizes"]) == 6 and max(row["sizes"]) == largest
        assert sum(max(0, n - 24) for n in row["sizes"]) == row["overflow"] == excess
        idx = {names.index(name): i for i, group in enumerate(row["members"]) for name in group}
        assert sum(idx[i] == idx[int(j)] for i, j in enumerate(d.argmin(1))) == row["kept"] == kept
        # The sum of squared distances to the mean also equals the pair sum divided by size.
        assert sum(
            sum(d[names.index(a), names.index(b)] ** 2 for a, b in combinations(g, 2)) / len(g)
            for g in row["members"]
        ) == pytest.approx(row["scatter"], abs=0.00000051)
        if key == "som":
            assert [idx[i] for i in range(len(x))] == memberships[grid["cells"]].tolist()
            assert row["sizes"] == [24, 16, 13, 15, 39, 32]
    assert ["black"] in saved["complete"]["members"]
    assert any({"lightblue", "pink"} <= set(g) for g in saved["kmeans"]["members"])
    assert not any({"lightblue", "pink"} <= set(g) for g in saved["som"]["members"])

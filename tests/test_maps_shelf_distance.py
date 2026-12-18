"""Changing the color difference changes the claimed shelf optimum and its bottleneck."""

import json
from itertools import permutations

import numpy as np
import pytest

from maps import color_difference as cd
from maps import colors, data, paths, shelf_distance


@pytest.mark.parametrize(
    "first,second,expected",
    [
        # Selected numerical checks from Sharma, Wu and Dalal (2005), Table 1.
        # The signed blue-region term, neutral hue, and both sides of 180 degrees.
        ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
        ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000),
        ((50, 0, 0), (50, -1, 2), 2.3669),
        ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792),
        ((50, 2.49, -0.001), (50, -2.49, 0.001), 7.1792),
        ((50, 2.49, -0.001), (50, -2.49, 0.0011), 7.2195),
        ((50, -0.001, 2.49), (50, 0.0009, -2.49), 4.8045),
        ((50, -0.001, 2.49), (50, 0.001, -2.49), 4.8045),
        ((50, -0.001, 2.49), (50, 0.0011, -2.49), 4.7461),
    ],
)
def test_published_formula_checks(first, second, expected):
    assert cd.ciede2000(first, second) == pytest.approx(expected, abs=0.00005, rel=0)
    assert cd.ciede2000(second, first) == cd.ciede2000(first, second)


def test_grays_have_only_lightness_and_the_middle_lightness_factor_is_one():
    hexes = ["#000000", "#ffffff", "#777777"]
    actual = cd.lab_d65(hexes)
    np.testing.assert_allclose(actual[:2], [[0, 0, 0], [100, 0, 0]], atol=1e-12)
    # Even tiny chroma gives a neutral color a hue in CIEDE2000.
    ramp = [f"#{i:02x}{i:02x}{i:02x}" for i in range(256)]
    np.testing.assert_array_equal(cd.lab_d65(ramp)[:, 1:], 0)
    assert cd.lab_d65(["#777778"])[0, 2] != 0
    for a in range(0, 51, 5):
        assert cd.ciede2000((a, 0, 0), (100 - a, 0, 0)) == 100 - 2 * a


def test_every_three_book_order_confirms_the_reversal():
    names, hexes = data.css_shelf()
    ix = [names.index(n) for n in shelf_distance.EXAMPLE]
    sample = [hexes[i] for i in ix]
    for dist, wanted in [
        (colors.distances(colors.oklab(sample)), [0, 1, 2]),
        (cd.differences(sample), [0, 2, 1]),
    ]:
        length, order = paths.held_karp_path(dist)
        all_orders = {
            p: sum(dist[i, j] for i, j in zip(p, p[1:], strict=False))
            for p in permutations(range(3))
        }
        assert length == min(all_orders.values())
        assert paths.canonical(order) == wanted


def test_recomputed_summary_and_the_black_lower_bound():
    saved = json.loads(shelf_distance.OUT.read_text())
    optimal = saved["orders"]["CIEDE2000 shortest"]["order"]
    assert saved == shelf_distance.results(optimal)
    names, hexes = data.css_shelf()
    d = cd.differences(hexes)
    np.testing.assert_allclose(d, d.T, atol=1e-13)
    np.testing.assert_equal(d.diagonal(), 0)
    black, gray = names.index("black"), names.index("darkslategray")
    assert sorted(optimal) == list(range(139))
    # Every path has an edge at black. Its cheapest edge is a lower bound on
    # every path's largest edge. The saved CIE path attains it.
    assert min((i for i in range(139) if i != black), key=lambda i: d[black, i]) == gray
    assert d[optimal[:-1], optimal[1:]].max() == d[black, gray]
    rows = saved["orders"]
    assert rows["shortest"]["Oklab"]["total"] < rows["greedy + 2-opt"]["Oklab"]["total"]
    assert rows["shortest"]["CIEDE2000"]["total"] > rows["greedy + 2-opt"]["CIEDE2000"]["total"]
    assert rows["CIEDE2000 shortest"]["CIEDE2000"]["total"] < rows["1D SOM"]["CIEDE2000"]["total"]
    assert (
        rows["CIEDE2000 shortest"]["CIEDE2000"]["largest"] < rows["1D SOM"]["CIEDE2000"]["largest"]
    )


@pytest.mark.parametrize("seed", range(3))
def test_new_cost_in_the_integer_program_against_every_small_order(seed):
    _, hexes = data.random_shelf(7, seed)
    d = cd.differences(hexes)
    wanted, _ = paths.brute_force_path(d)
    program, order = paths.exact_path(d)
    assert sorted(order) == list(range(7))
    assert program == pytest.approx(wanted, abs=1e-10)


def test_three_book_diagram_matches_the_saved_orders(tmp_path):
    saved = json.loads(shelf_distance.OUT.read_text())
    output = tmp_path / "shelf.svg"
    shelf_distance.draw_example(saved, output)
    assert output.read_bytes() == shelf_distance.FIGURE.read_bytes()

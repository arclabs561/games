from collections import Counter
from itertools import product

from pokemon.scale_neighbors import components, shells


def test_build_shells_match_cube_and_count_repeats():
    result = shells(
        Counter({(0, 0, 0): 5, (1, 0, 0): 3, (1, 1, 1): 1}),
        product(range(2), repeat=3),
        (0, 0, 0),
        lambda a, b: sum(x != y for x, y in zip(a, b, strict=True)),
    )
    assert [r["possible"] for r in result] == [1, 3, 3, 1]
    assert [r["seen"] for r in result] == [1, 1, 0, 1]
    assert [r["entries"] for r in result] == [5, 3, 0, 1]


def test_components_chain_and_keep_separate_groups():
    assert components([(1, 2), (2, 3), (8, 9)]) == [[1, 2, 3], [8, 9]]
    assert components([]) == []

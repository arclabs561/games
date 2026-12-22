import pytest

from pokemon.scale_branches import branches, draw


def test_prefix_counts_and_omitted_mass():
    rows = [
        {"champion": [[n] for n in trio]} for trio in ["ABC", "ABC", "ACB", "BAC", "CAB", "DAB"]
    ]
    counts, children = branches(rows)
    assert counts[()] == 6
    leads, omitted = children((), 3)
    assert leads[0] == (("A",), 3)
    assert omitted == 1
    assert children(("A",), 2) == ([(("A", "B"), 2), (("A", "C"), 1)], 0)
    assert children(("A", "B"), 2) == ([(("A", "B", "C"), 2)], 0)


def test_no_false_empty_diagram(tmp_path):
    with pytest.raises(ValueError, match="No selection"):
        draw([], tmp_path)

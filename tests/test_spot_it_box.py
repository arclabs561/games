"""Check the inference without depending on a third-party scan or its artwork."""

import pytest

from spot_it.box import read_mapping, repair
from spot_it.plane import has_spot_it_property, projective_plane, shared_counts


def test_identify_both_symbols_even_if_their_common_card_survives():
    a, b, *box = projective_plane(7)
    # Test the count for all 21,560 substitutions. Run the full repair
    # on a representative of each possible pair of mismatch counts.
    cases = set()
    for i, card in enumerate(box):
        for old in card:
            for new in set(range(57)) - card:
                changed = (card - {old}) | {new}
                matches = [len(changed & other) for other in box if other != card]
                misses, doubles = matches.count(0), matches.count(2)
                assert misses == 6 - sum(old in c and new not in c for c in (a, b))
                assert doubles == 7 - sum(new in c and old not in c for c in (a, b))
                if (misses, doubles) in cases:
                    continue
                cases.add((misses, doubles))
                draft = box.copy()
                draft[i] = changed
                assert repair(draft) == box
    assert cases == {(4, 7), (5, 6), (5, 7), (6, 5), (6, 6), (6, 7)}


def test_the_five_misses_and_seven_doubles_are_forced():
    a, b, *box = projective_plane(7)
    (snowman,) = a & b
    bulb = next(iter(a - b))
    for i, card in enumerate(box):
        if snowman in card:
            draft = box.copy()
            draft[i] = (card - {snowman}) | {bulb}
            assert shared_counts(draft) == {0: 5, 1: 1473, 2: 7}
            assert repair(draft) == box


@pytest.mark.parametrize("edits", [(3,), (2, 1), (1, 1, 1)])
def test_three_errors_even_when_concentrated_on_one_card(edits):
    box = projective_plane(7)[2:]
    for offset in range(len(box)):
        draft = box.copy()
        for j, count in enumerate(edits):
            i = (offset + 17 * j) % len(draft)
            old = sorted(box[i])[:count]
            new = sorted(set(range(57)) - box[i])[:count]
            draft[i] = (box[i] - set(old)) | set(new)
        assert repair(draft) == box


def test_four_errors_can_give_two_equally_close_boxes():
    a, b, _, *others = projective_plane(7)
    assert has_spot_it_property([a, *others]) and has_spot_it_property([b, *others])
    outsider = min(set(range(57)) - a - b)
    observed = (a & b) | set(sorted(a - b)[:3]) | set(sorted(b - a)[:3]) | {outsider}
    assert len(observed) == 8 and len(a - observed) == len(b - observed) == 4
    with pytest.raises(ValueError, match="no box"):
        repair([observed, *others])


def test_a_duplicate_cannot_be_restored_with_three_edits():
    box = projective_plane(7)[2:]
    assert repair(box) == box
    box[0] = box[1]
    with pytest.raises(ValueError, match="no box"):
        repair(box)


def test_read_as_rows_even_when_columns_form_a_plane(tmp_path):
    deck = projective_plane(7)
    deck[0], deck[1] = deck[1], deck[0]
    rows = [
        ",".join([str(i), *("1" if k in card else "" for k in range(57))])
        for i, card in enumerate(deck, 1)
    ]
    path = tmp_path / "mapping.txt"
    path.write_text("\n".join(rows), encoding="utf-8-sig")
    assert read_mapping(path) == deck
    assert deck != [frozenset(i for i, card in enumerate(deck) if k in card) for k in range(57)]

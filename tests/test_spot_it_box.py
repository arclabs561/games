"""Check the inference without depending on a third-party scan or its artwork."""

import pytest

from spot_it.box import read_mapping, repair
from spot_it.extend import complete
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


@pytest.mark.parametrize("edits", [(3,), (2, 1), (1, 1, 1)])
def test_one_missing_row_and_three_substitutions(edits):
    plane = projective_plane(7)
    box = plane[2:]
    # Lose each possible card in turn, then corrupt the surviving rows.
    for erased in range(len(box)):
        surviving = box[:erased] + box[erased + 1 :]
        draft = surviving.copy()
        for j, count in enumerate(edits):
            i = (erased + 17 * j) % len(draft)
            old = set(sorted(surviving[i])[:count])
            new = set(sorted(set(range(57)) - surviving[i])[:count])
            draft[i] = (surviving[i] - old) | new
        fixed = repair(draft)
        assert fixed == surviving
        recovered_plane = complete(fixed, 7)
        assert set(recovered_plane) == set(plane)
        absent = set(recovered_plane) - set(fixed)
        assert absent == {plane[0], plane[1], box[erased]}
        # All three additions make valid 55-card boxes. The observations
        # cannot identify which absent card was in the original box.
        assert all(has_spot_it_property([*fixed, card]) for card in absent)


@pytest.mark.parametrize("edits", [(), (1,), (2,), (1, 1), (3,), (2, 1), (1, 1, 1)])
def test_repair_at_the_guaranteed_missing_row_boundary(edits):
    budget = sum(edits)
    plane = projective_plane(7)
    size = 48 + 2 * budget
    for offset in range(len(plane)):
        surviving = (plane[offset:] + plane[:offset])[:size]
        draft = surviving.copy()
        for j, count in enumerate(edits):
            old = set(sorted(draft[j])[:count])
            new = set(sorted(set(range(57)) - draft[j])[:count])
            draft[j] = (draft[j] - old) | new
        assert repair(draft, max_errors=budget) == surviving


@pytest.mark.parametrize("budget", range(4))
def test_fewer_rows_are_outside_the_guarantee(budget):
    # These valid rows can be completed. The bound's failure says nothing
    # about impossibility, so report an unsupported size instead of no repair.
    rows = projective_plane(7)[: 47 + 2 * budget]
    with pytest.raises(ValueError, match="surviving rows"):
        repair(rows, max_errors=budget)


def test_repair_respects_the_declared_error_budget():
    box = projective_plane(7)[2:]
    draft = box.copy()
    draft[0] = (box[0] - {min(box[0])}) | {min(set(range(57)) - box[0])}
    with pytest.raises(ValueError, match="no box"):
        repair(draft, max_errors=0)
    assert repair(draft, max_errors=1) == box
    for budget in (-1, 4):
        with pytest.raises(ValueError, match="max_errors"):
            repair(box, max_errors=budget)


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

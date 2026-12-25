"""The two selection rules spend the same attempts without leaking scores."""

from copy import deepcopy

import pytest

from pokemon.p101_selection import nominees, race, rank


def first_scores():
    return {str(i): [16 - i, 16 - i] for i in range(16)}


def test_rank_preserves_inputs_and_randomizes_only_ties():
    ids = list(range(16))
    scores = {str(i): [5, 5] if i < 4 else [0, 0] for i in ids}
    original = deepcopy(scores)
    outcomes = [rank(ids, scores, str(seed)) for seed in range(64)]
    assert {r[0] for r in outcomes} == {0, 1, 2, 3}
    assert all(set(r[:4]) == {0, 1, 2, 3} for r in outcomes)
    assert outcomes == [rank(ids, scores, str(seed)) for seed in range(64)]
    assert ids == list(range(16)) and scores == original


@pytest.mark.parametrize("adaptive", [False, True])
def test_eight_attempts_and_new_evidence_can_change_the_winner(adaptive):
    ids, scores = list(range(16)), first_scores()
    before = deepcopy(scores)
    panels = {"0": [0, 0, 0], "1": [5, 0, 0], "2": [10, 0, 0], "3": [9, 70, 70]}
    calls = []

    def evaluate(entrants, offset, count):
        calls.append((entrants.copy(), offset, count))
        result = {str(i): panels[str(i)][offset : offset + count] for i in entrants}
        entrants.clear()
        return result

    result = race(ids, scores, "example", adaptive, evaluate)
    assert sum(len(entrants) * count for entrants, _, count in calls) == 8
    assert result["ranked"] == ids and result["scores"] == scores == before
    assert result["ids"] == ids and result["winner"] == 3
    if adaptive:
        assert calls == [([0, 1, 2, 3], 0, 1), ([2, 3], 1, 2)]
        assert result["stages"][0]["scores"] == {"0": [0], "1": [5], "2": [10], "3": [9]}
        assert result["stages"][1]["scores"] == {"2": [0, 0], "3": [70, 70]}
        assert result["stages"][1]["ranked"] == [3, 2]
    else:
        assert calls == [([0, 1, 2, 3], 0, 2)]
        assert result["stages"][0]["ranked"] == [3, 2, 1, 0]


def test_adaptive_elimination_does_not_read_later_scores_for_eliminated_teams():
    calls = []

    def evaluate(ids, offset, count):
        calls.append((ids, offset, count))
        if offset == 0:
            return {str(i): [0] for i in ids}
        assert set(ids) == {0, 1}
        return {str(i): [0, 1] for i in ids}

    result = race(list(range(16)), first_scores(), "eliminate", True, evaluate)
    assert result["winner"] == 0
    assert sum(len(v) for s in result["stages"] for v in s["scores"].values()) == 8


@pytest.mark.parametrize(
    "returned",
    [
        {"0": [1, 2]},
        {str(i): [1] for i in range(4)},
        {str(i): [1, 2] for i in range(5)},
        {str(i): [True, 2] for i in range(4)},
        {str(i): [71, 2] for i in range(4)},
        {str(i): [-1, 2] for i in range(4)},
    ],
)
def test_incomplete_or_invalid_callback_scores_are_rejected(returned):
    with pytest.raises(ValueError):
        race(list(range(16)), first_scores(), "invalid", False, lambda *_: returned)


def test_invalid_initial_samples_fail_before_evaluation():
    def unused(*_):
        raise AssertionError("Invalid samples reached the evaluator")

    with pytest.raises(ValueError):
        race(list(range(15)), first_scores(), "bad", False, unused)
    with pytest.raises(ValueError):
        race([0] * 16, first_scores(), "bad", False, unused)
    scores = first_scores()
    scores["0"].append(9)
    with pytest.raises(ValueError):
        race(list(range(16)), scores, "bad", False, unused)
    with pytest.raises(ValueError):
        rank([0, 1], {"0": [2], "1": [2, 3]}, "unequal")


def round_record(ids, winner):
    return dict(ids=ids, scores={str(i): [1, 2] for i in ids}, ranked=ids.copy(), winner=winner)


def test_nominees_fill_from_latest_rounds_without_duplicate_tickets():
    rounds = [
        round_record(list(range(16)), 0),
        round_record([0, *range(16, 31)], 0),
        round_record([0, *range(31, 46)], 31),
        round_record([31, *range(46, 61)], 31),
    ]
    assert nominees(rounds) == [0, 31, 46, 16]
    assert nominees(rounds[:1]) == [0, 1, 2, 3]
    for r, winner in zip(rounds, [1, 16, 32, 47], strict=True):
        r["winner"] = winner
    assert all(r["winner"] != r["ranked"][0] for r in rounds)
    assert nominees(rounds) == [1, 16, 32, 47]
    rounds[-1]["ranked"][0] = 999
    with pytest.raises(ValueError):
        nominees(rounds)

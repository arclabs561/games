"""Check complete, ordered battle coverage and balanced P9 scheduling."""

import pytest

from pokemon.race_schedule import assignments


@pytest.mark.parametrize(
    "teams,opponents", [(64, 15), (32, 31), (16, 62), (8, 125), (1, 4900), (2, 4900)]
)
@pytest.mark.parametrize("workers", [1, 7, 12, 32])
def test_p9_grid(teams, opponents, workers):
    jobs = assignments(teams, opponents, workers)
    assert len(jobs) == workers
    flattened = [
        (team, opponent) for entries in jobs for team, indices in entries for opponent in indices
    ]
    assert flattened == [(team, opponent) for team in range(teams) for opponent in range(opponents)]
    loads = [sum(len(indices) for _, indices in entries) for entries in jobs]
    assert max(loads) - min(loads) <= 1
    assert sum(bool(entries) for entries in jobs) == min(workers, teams * opponents)
    for entries in jobs:
        assert len({team for team, _ in entries}) == len(entries)
        for _, indices in entries:
            assert indices == list(range(indices[0], indices[-1] + 1))
    # Only worker boundaries can add fragments to the original team rows.
    assert sum(map(len, jobs)) <= teams + workers - 1


@pytest.mark.parametrize("teams,opponents", [(0, 5), (3, 0), (0, 0)])
def test_empty_grid(teams, opponents):
    assert assignments(teams, opponents, 3) == [[], [], []]


def test_more_workers_than_battles():
    assert assignments(2, 1, 3) == [[(0, [0])], [(1, [0])], []]


@pytest.mark.parametrize("counts", [(-1, 2, 1), (2, -1, 1), (2, 2, 0)])
def test_bad_counts(counts):
    with pytest.raises(ValueError):
        assignments(*counts)

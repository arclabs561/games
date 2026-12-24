"""Copying rules spend equal budgets and learn only from what they tried."""

import numpy as np
import pytest

from pokemon.copying import (
    ARMS,
    GENERATIONS,
    WIDTH,
    History,
    conformist,
    islands,
    learners,
    neighbors,
    search,
    shortlist,
)

N = 30
VALUE = np.linspace(6, 0, N)


def attempt(trios, _):
    return [VALUE[list(t)].sum() for t in trios]


@pytest.mark.parametrize("rule", ARMS)
def test_every_rule_makes_600_attempts_on_valid_trios(rule):
    h = search(rule, attempt, N, np.random.default_rng(0))
    assert len(h.trios) == WIDTH * GENERATIONS == 600
    assert np.bincount(h.generation).tolist() == [WIDTH] * GENERATIONS
    assert all(len(set(t)) == 3 and max(t) < N for t in h.trios)
    assert h.scores == pytest.approx(attempt(h.trios, 0))


@pytest.mark.parametrize("rule", [r for r in ARMS if r != "nobody"])
def test_every_learning_rule_improves_on_a_clean_problem(rule):
    h = search(rule, attempt, N, np.random.default_rng(1))
    s = np.reshape(h.scores, (GENERATIONS, WIDTH)).mean(1)
    assert s[-3:].mean() > s[0] + 1


def test_shortlist_separates_a_lucky_trio_from_good_members():
    h = History(6)
    rng = np.random.default_rng(0)
    trios = [tuple(int(i) for i in rng.choice(6, 3, replace=False)) for _ in range(400)]
    trios = [t for t in trios if set(t) != {3, 4, 5}]
    h.add(trios, [10.0 * (0 in t) for t in trios], 0)
    h.add([(3, 4, 5)], [30.0], 1)
    assert shortlist(h, 1, own=True) == [(3, 4, 5)]
    assert 0 in shortlist(h, 1)[0]


def test_fit_ignores_a_harder_list():
    h = History(4)
    h.add([(0, 1, 2), (0, 1, 3)] * 50, [20.0, 10.0] * 50, 0)
    h.add([(0, 1, 3), (0, 1, 2)] * 50, [0.0, 10.0] * 50, 1)
    w, _ = h.fit()
    assert w[2] - w[3] == pytest.approx(10, rel=0.1)


def test_neighbors_change_one_member_and_keep_order():
    trios = [(0, 1, 2), (3, 4, 5)]
    for old, new in zip(trios, neighbors(np.random.default_rng(0), N, trios), strict=True):
        assert sum(a != b for a, b in zip(old, new, strict=True)) == 1


def test_only_lamarck_passes_on_the_learned_member():
    """Species 0 is the only good one. Learners find it, so writing back spreads it."""

    def reward(trios, _):
        return [10.0 * (0 in t) for t in trios]

    def share(write):
        h = [learners(reward, N, np.random.default_rng(s), write) for s in range(20)]
        born = [x.trios[WIDTH * 2 : WIDTH * 2 + WIDTH // 2] for x in h]
        return np.mean([0 in t for b in born for t in b])

    assert share(True) > share(False)


def test_conformist_favors_the_majority_beyond_its_share():
    h = History(N)
    h.add([(0, 1, 2)] * 30 + [(3, 4, 5)] * 10, [1.0] * 40, 0)
    picks = np.bincount(np.ravel(conformist(h, np.random.default_rng(0))), minlength=N)
    assert picks[:3].min() > picks[3:].max()


def test_islands_keep_members_apart_without_migration():
    h = History(40)
    groups = [[(10 * k + a, 10 * k + b, 10 * k + c) for a, b, c in TEN] for k in range(4)]
    h.add([t for g in groups for t in g], [1.0] * 40, 0)
    out = islands(h, np.random.default_rng(0))
    home = [sum(i // 10 == k for t in out[10 * k : 10 * k + 10] for i in t) for k in range(4)]
    assert min(home) > 22


TEN = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 0, 3), (1, 4, 6), (2, 5, 7), (8, 9, 1)]
TEN += [(3, 6, 9), (0, 5, 8), (2, 4, 9)]

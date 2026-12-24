"""Set selection, sampling and exact replay checks for P90 and P91."""

import itertools

import numpy as np

from pokemon.p90 import centered, design, ranked, ridge
from pokemon.p91 import pick, sample


def test_member_scores_recover_an_additive_game():
    species = list("ABCDEFG")
    index = {s: i for i, s in enumerate(species)}
    rows = [list(p) for p in itertools.permutations(species, 3)] * 20
    value = dict(zip(species, (9, 7, 5, 0, -1, -2, -3), strict=True))
    y = np.array([sum(value[s] for s in r) + 4 * (r[0] == "C") for r in rows], float)
    order = ranked(ridge(design(rows, index), y - y.mean()), species)
    assert order[0][0] == ["C", "A", "B"]
    assert len(order) == 35 and len({tuple(sorted(n)) for n, _ in order}) == 35
    assert [v for _, v in order] == sorted((v for _, v in order), reverse=True)


def test_group_means_are_removed():
    z = centered(np.array([1.0, 3, 10, 14]), np.array([0, 0, 1, 1]))
    assert z.tolist() == [-1, 1, -2, 2]


def entry(name, score):
    return dict(team=[dict(species=s) for s in name], test=[score])


def test_pick_skips_a_trio_already_taken():
    sets = dict(
        model=[entry("ABC", 5), entry("ABD", 4)],
        finalists=[entry("CBA", 9), entry("XYZ", 3)],
        anchor=[entry("LMN", 1)],
        random=[entry("PQR", 1), entry("STU", 2), entry("VWX", 3)],
    )
    assert ["".join(m["species"] for m in t["team"]) for t in pick(sets)] == [
        "ABC",
        "XYZ",
        "LMN",
        "STU",
    ]


def test_sampling_uses_only_the_first_half_and_reports_its_chance():
    wins = np.ones((1, 4, 32))
    wins[0, 2, :16] = 0
    wins[0, 1, 16:] = 0
    picks = sample(wins, "x")
    chance = {p["battle"]: p["chance"] for p in picks}
    assert np.isclose(chance[2], 1.02 / 1.08)
    assert all(np.isclose(v, 0.02 / 1.08) for k, v in chance.items() if k != 2)

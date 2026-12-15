"""Usage weights do not specify which native attack a Pokémon selects."""

import json
from collections import Counter
from itertools import combinations, pairwise
from math import prod

import numpy as np
import pytest

from pokemon import weighted_chart as study
from pokemon.pokemon_types import gen6
from pokemon.scoring import by_typing, pokemon_table


def test_published_records_and_each_month():
    record = study.results()
    saved = json.loads(study.RESULTS.read_text())
    # BLAS implementations may sum in different orders.
    for current, prior in zip(record["results"], saved["results"], strict=True):
        for metric in ("attack", "defense_best", "defense_random"):
            assert current[metric]["typing"] == prior[metric]["typing"]
            assert current[metric]["multiplier"] == pytest.approx(
                prior[metric]["multiplier"], abs=1e-12
            )
    assert record["candidates"] == 162
    assert record["comparison_opponents"] == 147
    for policy, entries in record["pooled_1500_scores"].items():
        for typing, scores in entries.items():
            assert scores == pytest.approx(saved["pooled_1500_scores"][policy][typing], abs=1e-12)
    month = [r for r in record["results"] if r["month"] != "pooled"]
    assert len(month) == 48
    assert Counter(r["attack"]["typing"] for r in month) == {"ground/ice": 48}
    assert Counter(r["defense_best"]["typing"] for r in month) == {
        "electric/flying": 28,
        "flying/steel": 20,
    }
    assert Counter(r["defense_random"]["typing"] for r in month) == {"flying/steel": 48}


def test_weighted_scores_against_scalar_type_chart():
    rows = json.loads((study.HERE / "results/usage-typings.json").read_text())["typings"]
    rows = [
        r
        for r in rows
        if r["format"] == "gen9ou" and r["cutoff"] == 1500 and r["month"] == "pooled"
    ]
    candidates = sorted(by_typing(pokemon_table(9)))
    matrices = study.matchups(candidates, [tuple(r["typing"].split("/")) for r in rows])
    weights = np.array([r["share"] for r in rows])
    scores = [m @ weights / weights.sum() for m in matrices]
    for i, candidate in enumerate(candidates):
        a = d = s = total = 0
        for row in rows:
            opponent, weight = row["typing"].split("/"), row["share"]
            dealt = [prod(gen6[t].get(o, 1) for o in opponent) for t in candidate]
            received = [prod(gen6[o].get(t, 1) for t in candidate) for o in opponent]
            a += weight * max(dealt)
            d += weight * max(received)
            s += weight * sum(received) / len(received)
            total += weight
        expected = [s[i] for s in scores]
        assert [a / total, d / total, s / total] == pytest.approx(expected, abs=1e-12)


def test_same_attacker_usage_two_attack_choices():
    # Ground/Water against Steel/Flying: Ground does 0 and Water does 1.
    # Changing attack policy changes the mean without changing the opponent.
    _, best, split = study.matchups([("flying", "steel")], [("ground", "water")])
    assert best[0, 0] == 1 and split[0, 0] == 0.5
    candidates = [("fairy", "steel"), ("flying", "steel")]
    _, best, split = study.matchups(candidates, [("ground", "water")])
    np.testing.assert_array_equal(best[:, 0], [2, 1])
    np.testing.assert_array_equal(split[:, 0], [1.5, 0.5])


def test_a_strict_reversal_needs_two_opponents_or_a_third_attack():
    # Check even typings that have no representative in this generation.
    types = [(t,) for t in gen6] + list(combinations(gen6, 2))
    _, best, split = study.matchups(types, types)
    for worst, mean in zip(best.T, split.T, strict=True):
        # Every strictly larger worst hit gives at least as large a mean.
        for low, high in pairwise(np.unique(worst)):
            assert mean[worst == low].max() <= mean[worst == high].min()

    steel = ("flying", "steel")
    defenders = [steel, ("electric", "flying")]
    _, best, split = study.matchups(defenders, [("normal",), ("fire", "poison")])
    np.testing.assert_array_equal(split.mean(axis=1), [0.75, 1])
    np.testing.assert_array_equal(best.mean(axis=1), [1.25, 1])

    _, best, split = study.matchups([steel, ("normal",)], [("fire", "poison", "ground")])
    np.testing.assert_array_equal(split[:, 0], [2 / 3, 1])
    np.testing.assert_array_equal(best[:, 0], [2, 1])

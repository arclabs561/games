"""Bounded proposal and inheritance checks using the real evolutionary transition."""

import random
import subprocess
from copy import deepcopy
from dataclasses import asdict

import pytest

from pokemon.adaptive_edits import AdaptiveRefinement, Strategy, transfer
from pokemon.overnight import Box
from pokemon.p76 import advance, founders
from pokemon.p76_pool import prepare
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


def test_geometric_inheritance_and_bounds():
    left = Strategy(weights=(1, 4, 9, 16, 25, 36), ev_step=4, neighbors=4)
    right = Strategy(weights=(1,) * 6, ev_step=64, neighbors=100)
    child = left.inherit(right, random.Random(3), sigma=0)
    assert child.weights == pytest.approx((1, 2, 3, 4, 5, 6))
    assert child.ev_step == pytest.approx(16)
    assert child.neighbors == pytest.approx(20)
    with pytest.raises(ValueError):
        Strategy(weights=(0, 1, 1, 1, 1, 1))
    rng = random.Random(11)
    for _ in range(1000):
        child = child.inherit(child, rng, 1)
        assert 4 <= child.ev_step <= 252 and 1 <= child.neighbors <= 209


def test_training_transfers_preserve_budget():
    evs = dict(hp=252, atk=252, defense=0, spa=0, spd=0, spe=6)
    evs["def"] = evs.pop("defense")
    for i in range(100):
        x = transfer(evs, 8, random.Random(i))
        assert x and sum(x.values()) == 510
        assert all(0 <= v <= 255 for v in x.values())
        assert sum(abs(v - evs[s]) for s, v in x.items()) in (8, 16)
    assert transfer(dict.fromkeys(evs, 0), 8, random.Random(1)) is None


@pytest.mark.skipif(
    not SHOWDOWN_ROOT.exists() or not EMERALD_ROOT.exists(), reason="Pinned engine required"
)
def test_heritable_rates_change_the_real_population_and_keep_it_legal():
    with subprocess.Popen(
        ["node", "pokemon/p18_validate.js", str(SHOWDOWN_ROOT), str(EMERALD_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        sampler = AdaptiveRefinement(EMERALD_ROOT, proc, Box(EMERALD_ROOT).names)
        sampler.presets = prepare(sampler, EMERALD_ROOT)
        start = founders(sampler, 778)
        for target, weights in [
            ("species", (100, 1, 1, 1, 1, 1)),
            ("training", (1, 1, 1, 1, 100, 1)),
        ]:
            builds = [dict(deepcopy(b), strategy=asdict(Strategy(weights=weights))) for b in start]
            initial = deepcopy(builds)
            row: dict = dict(candidates=builds, seed=778, arm="mate", rounds=[])
            ids = list(range(64))
            for _ in range(2):
                row["rounds"].append(dict(ids=ids, scores={str(i): [i % 37] for i in ids}))
                ids = advance(row, sampler)
                children = [builds[i] for i in ids[4:]]
                assert sum(c["op"] == target for c in children) > 40
                assert all(
                    c["strategy"] != initial[0]["strategy"] and sampler.accepted(c["team"])
                    for c in children
                )
            assert builds[:64] == initial

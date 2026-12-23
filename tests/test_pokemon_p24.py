import random
from pathlib import Path

import pytest

from pokemon.p18_builds import Builds
from pokemon.p24 import generate, key, ranking, starting_teams, summarize

SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")


def test_protected_incumbent_and_paired_margin():
    assert ranking(random.Random(0), [[70, 70], [34, 34], [35, 33]]) == [2, 1]
    s = summarize([[k] * 128 for k in range(6)], 2)
    assert s["primary"]["interval"] == [2, 2] and s["primary"]["longer"] == 128
    assert s["aggregate"]["difference"] == 3


@pytest.mark.skipif(not SIM.exists(), reason="Showdown required")
def test_lineup_edits_preserve_reference():
    ref, donors = starting_teams()
    original = key(ref)
    with Builds(SIM, 100) as box:
        pop = generate(random.Random(2001), box, [ref, *donors], donors)
        assert len(set(map(key, pop))) == 16
        assert key(pop[0]) == original == key(ref)
        assert all(box.valid(pop))

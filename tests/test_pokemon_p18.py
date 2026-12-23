import random
from pathlib import Path

import pytest

from pokemon.emerald_streak import Streak
from pokemon.p18 import ARMS, block_panel, race, spread
from pokemon.p18_builds import Builds
from pokemon.p18_search import Search, canonical

SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")
ROOT = Path("/tmp/frontier-pret")


def test_halving_and_bootstrap():
    total = []

    def play(stage, entries, panel):
        total.extend([1] * len(entries) * len(panel))
        return [[(int(i >= 32),)] * len(panel) for i in entries]

    order, scores, first = race(list(range(64)), list(range(64)), play, random.Random(9))
    assert len(total) == 1280
    assert set(order[:32]) == set(range(32, 64))
    assert scores[order[0]] == 64 and len(first[0]) == 8
    assert spread([[0, 0]] * 5)["interval"] == [0, 0]
    assert canonical([(1, 2), (2, 1), (1, 2)]) == ((1, 2), (2, 1))


@pytest.mark.skipif(not (SIM.exists() and ROOT.exists()), reason="Pinned data required")
def test_proposals_and_open_level():
    tower = Streak(ROOT)
    tower.open_level = 100
    panel = block_panel(tower)
    assert len(panel) == 224 and all(m["level"] == 100 for e in panel for m in e["rival"])
    assert all(len({e["trainer"] for e in panel[i : i + 7]}) == 7 for i in range(0, 224, 7))
    with Builds(SIM, 100) as box:
        for a in ARMS:
            search = Search(box, 930, a)
            entries = search.initial(930)
            search.update(entries, list(range(64)), [0] * 64, [[0] * 8] * 64, panel[:8])
            nxt = search.next()
            assert len(nxt) == len(set(map(search.key, nxt))) == 64
            assert all(box.valid([t for t, _ in nxt]))

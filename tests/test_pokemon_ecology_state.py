"""Restoring a population must reproduce its next decisions and retirement."""

import json
import random
from collections import deque

import pytest

from pokemon.ecology_state import restore, snapshot
from pokemon.mating import Ecology, transfer
from pokemon.overnight import features


class Box:
    def materialize(self, gene):
        name, goal, _, move = gene
        return {"moves": [move], "evs": {"hp": 4 * goal}}, {}

    def draw(self, rng):
        return (*(self.gene(n) for n in rng.sample(range(300), 3)), "power")

    def mutate(self, parents, rng, record=None):
        parent = rng.choice(parents)
        slot = rng.randrange(3)
        if record is not None:
            record.update(a=parent, b=None, slot=slot)
        names = {g[0] for g in parent[:3]}
        n = rng.choice([n for n in range(300) if str(n) not in names])
        return transfer(parent, slot, self.gene(n)), "species"

    @staticmethod
    def gene(n):
        return str(n), 0, "", "Surf"


@pytest.mark.parametrize("experimental", [False, True])
def test_roundtrip_reproduces_next_proposal_and_survival(experimental):
    box = Box()
    parents = [(*(box.gene(i * 3 + j) for j in range(3)), "power") for i in range(32)]
    eco = Ecology(box, parents, random.Random(17))
    history = deque(((features(p), i % 15) for i, p in enumerate(parents)), maxlen=50)
    # Warm caches and change every persistent field through a real generation.
    children = eco.propose(parents, history, experimental)
    ranked = children + parents
    profile = {p: tuple((i + j) % 2 for j in range(15)) for i, p in enumerate(ranked)}
    parents, _ = eco.retire(ranked, profile, experimental)
    for p in parents:
        history.append((features(p), 8))
    record = json.loads(json.dumps(snapshot(eco, parents, history), allow_nan=False))
    resumed, ps, hs = restore(box, record)
    assert snapshot(resumed, ps, hs) == record
    assert hs.maxlen == 50 and resumed.archive.maxlen == 48
    assert resumed.rng.getstate() == eco.rng.getstate()
    a = eco.propose(parents, history, experimental)
    b = resumed.propose(ps, hs, experimental)
    assert a == b and eco.births == resumed.births
    ranking = a + parents
    profile = {p: tuple((i + j) % 2 for j in range(15)) for i, p in enumerate(ranking)}
    assert eco.retire(ranking, profile, experimental) == resumed.retire(
        ranking, profile, experimental
    )


def test_snapshot_is_detached_and_versioned():
    box = Box()
    parents = [(*(box.gene(j) for j in range(3)), "power")]
    eco = Ecology(box, parents, random.Random(1))
    record = snapshot(eco, parents, deque(maxlen=12))
    eco.age[parents[0]] = 900
    other, _, _ = restore(box, record)
    assert other.age[parents[0]] == 0
    with pytest.raises(ValueError, match="version"):
        restore(box, dict(record, version=2))

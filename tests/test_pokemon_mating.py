"""Behavioral tests for inherited mating choices, sibling controls and retirement."""

import random

import pytest

from pokemon.mating import (
    Ecology,
    Traits,
    complement,
    distance,
    inherit,
    lexicase,
    transfer,
)
from pokemon.overnight import repair


class Box:
    def materialize(self, gene):
        name, goal, _, move = gene
        return {"moves": [move], "evs": {"hp": 4 * (goal % 2)}}, {}

    def draw(self, rng):
        names = rng.sample(range(300), 3)
        return (*(self.gene(n, rng.randrange(4)) for n in names), "power")

    def mutate(self, parents, rng, record=None):
        parent = rng.choice(parents)
        slot = rng.randrange(3)
        if record is not None:
            record.update(a=parent, b=None, slot=slot)
        absent = [n for n in range(300) if str(n) not in {g[0] for g in parent[:3]}]
        return transfer(parent, slot, self.gene(rng.choice(absent))), "species"

    @staticmethod
    def gene(n, goal=0, item=""):
        return str(n), goal, item, "Surf"


def parents(count=32):
    return [(*(Box.gene(3 * i + j) for j in range(3)), "power") for i in range(count)]


def test_whole_build_transfer_and_item_repair():
    team = parents(1)[0]
    donor = Box.gene(100, 1, "Leftovers")
    child = transfer(team, 1, donor)
    assert child == (team[0], donor, team[2], team[3])
    assert transfer(team, 1, team[0]) is None
    occupied = (Box.gene(0, item="Leftovers"), *team[1:])
    assert transfer(occupied, 1, donor) is None
    repaired = repair([Box.gene(i, item="Leftovers") for i in range(3)], "damage")
    assert [g[2] for g in repaired[:3]] == ["Leftovers", "", ""]


def test_traits_inherit_and_mutate_reproducibly():
    a, b = Traits("near", 0.1), Traits("cover", 0.6)

    def sample():
        rng = random.Random(4)
        return [inherit(rng, a, b) for _ in range(200)]

    draws = sample()
    assert draws == sample()
    assert a in draws and b in draws
    assert any(t.preference not in {a.preference, b.preference} for t in draws)
    assert all(t.rate in (0.1, 0.3, 0.6) for t in draws)


def test_lexicase_preserves_specialists_and_rejects_dominated():
    teams = parents(3)
    profiles = {teams[0]: (1, 0) + (0,) * 13, teams[1]: (0, 1) + (0,) * 13, teams[2]: (0,) * 15}
    choices = {lexicase(teams, profiles, random.Random(i)) for i in range(100)}
    assert choices == set(teams[:2])
    assert distance((1, 0, 1), (0, 1, 1)) == 2
    assert complement((1, 0, 1), (0, 1, 1)) == 1


@pytest.mark.parametrize("mode", ["near", "cover"])
def test_proposals_keep_four_matched_pairs_and_distinct_builds(mode):
    initial = parents()

    def generate():
        ecology = Ecology(Box(), initial, random.Random(19))
        ecology.traits = {t: Traits(mode, 0.3) for t in initial}
        ecology.profile = {
            t: tuple((i >> (j % 5)) & 1 for j in range(15)) for i, t in enumerate(initial)
        }
        children = ecology.propose(initial, [], True)
        return ecology, children

    ecology, children = generate()
    other, repeated = generate()
    assert children == repeated and ecology.births == other.births
    assert len(children) == len({ecology.key(t) for t in children}) == 32
    assert not {ecology.key(t) for t in initial} & {ecology.key(t) for t in children}
    for pair in range(4):
        siblings = [(c, m) for c, m in ecology.births.items() if m["pair"] == pair]
        assert len(siblings) == 2
        (preferred, a), (control, b) = siblings
        assert (a["op"], b["op"]) == ("preferred", "paired_random")
        assert a["a"] == b["a"] and a["slot"] == b["slot"]
        assert preferred[3] == control[3] == a["a"][3]
        assert all(preferred[i] == control[i] == a["a"][i] for i in range(3) if i != a["slot"])
        metric = distance if mode == "near" else complement
        left = metric(ecology.profile[a["a"]], ecology.profile[a["b"]])
        right = metric(ecology.profile[b["a"]], ecology.profile[b["b"]])
        assert left <= right if mode == "near" else left >= right


def test_goal_aliases_deduplicate_and_retirement_protects_champion():
    initial = parents(40)
    ecology = Ecology(Box(), initial, random.Random(7))
    alias = ((initial[0][0][0], 2, "", "Surf"), *initial[0][1:])
    assert alias != initial[0] and ecology.key(alias) == ecology.key(initial[0])
    ecology.age = {p: 12 if i < 6 else 0 for i, p in enumerate(initial)}
    ecology.births = {}
    profile = {p: (i % 2,) * 15 for i, p in enumerate(initial)}
    kept, dead = ecology.retire(initial, profile, True)
    assert dead == initial[1:5]
    assert kept == initial[:1] + initial[5:32] + initial[32:36]
    assert len(kept) == len(set(kept)) == 32
    assert ecology.age[initial[0]] == 13
    assert set(ecology.profile) == set(ecology.traits) == set(kept)
    assert list(ecology.archive) == kept[:4]

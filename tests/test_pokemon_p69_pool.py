import pytest

from pokemon.p69_pool import Pool
from tests.frontier_paths import EMERALD_ROOT


@pytest.fixture(scope="module")
def pool():
    root = EMERALD_ROOT
    if not root.exists():
        pytest.skip("Pinned Emerald unavailable")
    return Pool(root, ["Salamence", "Metagross", "Smeargle", "Snorlax"])


def team(a, b, c):
    return [
        dict(species=n, level=50, moves=m)
        for n, m in [("Salamence", a), ("Metagross", b), ("Smeargle", c)]
    ]


def test_broad_pool_prior_stage_egg_tutor_sketch(pool):
    assert {"Dragon Dance", "Hydro Pump", "Dragon Claw", "Toxic", "Protect", "Rock Slide"} <= set(
        pool.moves["Salamence"]
    )
    assert "Meteor Mash" in pool.moves["Metagross"]
    assert "Spore" in pool.moves["Smeargle"]
    assert len(pool.moves["Smeargle"]) == 352
    assert not {"Sketch", "Struggle", "Unavailable"} & set(pool.moves["Smeargle"])


def test_resource_allocation_uses_alternative_routes(pool):
    # Aerial Ace consumes the one TM40 on each native learner.
    assert not pool.valid(team(["Aerial Ace"], ["Aerial Ace"], ["Spore"]))
    # Smeargle obtains the same move through Sketch without consuming TM40.
    assert pool.valid(team(["Aerial Ace"], ["Meteor Mash"], ["Aerial Ace"]))
    assert not pool.valid(team(["Psycho Boost"], ["Meteor Mash"], ["Spore"]))
    assert not pool.valid(team(["Protect", "Protect"], ["Meteor Mash"], ["Spore"]))

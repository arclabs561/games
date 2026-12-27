import json
import shutil
import subprocess
from collections import Counter

import numpy as np
import pytest

from pokemon.evolve import battles
from pokemon.evolve.universe import PARTS, Universe

pytestmark = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir() or not shutil.which("node"),
    reason="Requires frontier-setup",
)


# How many species each game has in all: 151, 251, 386 and 493, less those that the tournament bans.
@pytest.mark.parametrize(
    ("game", "count"), [("blue", 151), ("gold", 251), ("emerald", 386), ("platinum", 493)]
)
def test_every_species_that_is_not_banned_can_be_drawn(game, count):
    u = Universe(game)
    banned = u.spec["teams"]["banned"]
    numbers = {s["number"] for s in u.species.values()}
    assert len(numbers) == count - len(banned)
    assert not set(u.species) & set(banned)


@pytest.mark.parametrize("game", ["blue", "gold", "sapphire", "emerald", "platinum"])
def test_random_members_are_legal_and_vary_in_everything(game):
    u, rng = Universe(game), np.random.default_rng(3)
    some = [u.member(rng) for _ in range(60)]
    assert not any(u.faults(m) for m in some)
    assert len({m["species"] for m in some}) > 45
    assert len({str(m["ivs"]) for m in some}) > 50
    if u.gen > 1:
        assert len({m["item"] for m in some}) > 25
    if u.gen > 2:
        assert len({m["nature"] for m in some}) > 15 and len({str(m["evs"]) for m in some}) > 50
        assert all(sum(m["evs"].values()) <= 510 and max(m["evs"].values()) <= 252 for m in some)


def test_a_mutation_changes_one_part_and_every_part_can_change():
    u, rng = Universe("emerald"), np.random.default_rng(4)
    seen: Counter = Counter()
    for _ in range(120):
        m = u.member(rng)
        new, part, _ = u.vary(rng, m)
        assert not u.faults(new)
        key = "moves" if part == "move" else part
        assert {k for k in m if m[k] != new[k]} == ({key} if part else set())
        seen[part] += 1
    assert {*PARTS} <= {*seen}


def test_a_child_of_two_members_has_only_what_they_had():
    u, rng = Universe("emerald"), np.random.default_rng(5)
    a = u.member(rng)
    b = a
    for _ in range(12):
        b, *_ = u.vary(rng, b)
    kids = [u.blend(rng, a, b) for _ in range(20)]
    for kid in kids:
        assert {*kid["moves"]} <= {*a["moves"], *b["moves"]}
        assert all(kid[k] in (a[k], b[k]) for k in a if k not in ("moves", "ivs"))
        assert all(v in (a["ivs"][k], b["ivs"][k]) for k, v in kid["ivs"].items())
    assert len({str(k) for k in kids}) > 5


def test_training_and_inborn_values_change_in_small_steps():
    u, rng = Universe("emerald"), np.random.default_rng(6)
    m, seen = u.member(rng), Counter()
    for _ in range(200):
        new, part, _ = u.vary(rng, m)
        if part in ("evs", "ivs"):
            differ = [k for k in m[part] if m[part][k] != new[part][k]]
            assert len(differ) == (2 if part == "evs" else 1)
            assert (
                part == "ivs"
                or sum(new["evs"].values()) == sum(m["evs"].values())
                and max(new["evs"].values()) <= 252
            )
            seen[part] += 1
        m = new
    assert min(seen.values()) > 15


def test_a_nature_can_spread_to_another_species():
    u, rng = Universe("emerald"), np.random.default_rng(7)
    m = u.member(rng) | dict(nature="Bold")
    others = [u.member(rng) | dict(nature="Jolly") for _ in range(4)]
    natures = Counter(
        new["nature"]
        for new, part, _ in (u.vary(rng, m, others) for _ in range(300))
        if part == "nature"
    )
    # Half of the changes take it over, and the others draw one of 25.
    assert 0.35 < natures["Jolly"] / natures.total() < 0.75


@pytest.mark.parametrize("game", ["emerald", "gold", "platinum"])
def test_the_numbers_of_a_team_are_those_of_the_simulator(game):
    u, rng = Universe(game, 6), np.random.default_rng(2)
    team = u.team(rng)
    code = "const {Dex, Battle} = require(process.argv[1]), [team, mod] = JSON.parse(process.argv[2]); const b = new Battle({formatid: Dex.mod(mod).gen === 3 ? 'gen3customgame' : `gen${Dex.mod(mod).gen}customgame`, p1: {name: 'a', team}, p2: {name: 'b', team}}); console.log(JSON.stringify(b.p1.pokemon.map(p => Object.values(p.baseStoredStats))))"
    done = subprocess.run(["node", "-e", code, str(battles.DEPS / "showdown/dist/sim"), json.dumps([team, u.rules])], capture_output=True, text=True, check=True)  # fmt: skip
    for member, real in zip(team, json.loads(done.stdout), strict=True):
        if member["species"] != "Shedinja":
            assert [int(x) for x in u.stats(member)] == real, member
    weak = [m | dict(moves=["splash"]) for m in team]
    assert u.numbers(weak)[:6] == u.numbers(team)[:6] and u.numbers(weak)[6:] == [0, 0, 0]

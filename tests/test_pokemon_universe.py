import json
import shutil
import subprocess
from collections import Counter

import numpy as np
import pytest

from pokemon.evolve import battles
from pokemon.evolve.universe import PARTS, STATS, Universe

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


USAGE = {
    "pokemon": {
        "swampert": {
            "moves": {"earthquake": 0.9, "icebeam": 0.6, "hiddenpowergrass": 0.3, "surf": 0.3, "protect": 0.1, "notamove": 0.9},
            "items": {"leftovers": 0.8, "salacberry": 0.2, "nothing": 0.5},
            "abilities": {"torrent": 1.0},
            "spreads": {"Relaxed:252/0/216/0/40/0": 0.3, "Adamant:40/252/0/0/0/216": 0.1},
        }
    }
}  # fmt: skip


def test_a_hint_draws_new_parts_as_often_as_people_use_them(tmp_path):
    (tmp_path / "usage.json").write_text(json.dumps(USAGE))
    u, rng = Universe("emerald", 6, "gen3ou"), np.random.default_rng(8)
    u.learn(tmp_path / "usage.json")
    u.hint = 1.0
    have: dict = dict(name="", species="Swampert", moves=["roar", "toxic", "rest", "sleeptalk"], item="Leftovers", ability="Torrent", nature="Hardy", evs=dict.fromkeys(STATS, 84), ivs=dict.fromkeys(STATS, 31), gender="M", level=100, shiny=False)  # fmt: skip
    came: dict = {k: Counter() for k in PARTS}
    for _ in range(600):
        new, part, source = u.vary(rng, have)
        assert source is None and not u.faults(new)
        if part == "move":
            ((x,),) = ({*new["moves"]} - {*have["moves"]},)
            came[part][x] += 1
            assert x != "hiddenpower" or u.kind(new["ivs"]) == "Grass"
        else:
            came[part][str(new[part])] += 1
    assert {*came["move"]} == {"earthquake", "icebeam", "hiddenpower", "surf", "protect"}
    assert came["move"]["earthquake"] > 2 * came["move"]["surf"] > 2 * came["move"]["protect"]
    # What it has already is no change, so the other item and the only ability leave one choice and none.
    assert {*came["item"]} == {"Salac Berry"} and not came["ability"]
    assert came["nature"]["Relaxed"] > came["nature"]["Adamant"] > 0 == came["nature"]["Jolly"]
    assert {*came["evs"]} == {str(dict(zip(STATS, x, strict=True))) for x in ((252, 0, 216, 0, 40, 0), (40, 252, 0, 0, 0, 216))}  # fmt: skip


def test_without_a_hint_or_for_a_pokemon_nobody_uses_changes_come_evenly(tmp_path):
    (tmp_path / "usage.json").write_text(json.dumps(USAGE))
    plain, taught = Universe("emerald", 6, "gen3ou"), Universe("emerald", 6, "gen3ou")
    taught.learn(tmp_path / "usage.json")
    one, two = np.random.default_rng(9), np.random.default_rng(9)
    some = [plain.member(one) for _ in range(30)]
    assert some == [taught.member(two) for _ in range(30)]
    # With the hint faded away, a run draws the same random numbers as one that never had it.
    assert [plain.vary(one, m) for m in some] == [taught.vary(two, m) for m in some]
    taught.hint = 1.0
    others = [m for m in some if m["species"] != "Swampert"]
    assert sum(taught.vary(two, m)[1] != "" for m in others) > 0.9 * len(others)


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

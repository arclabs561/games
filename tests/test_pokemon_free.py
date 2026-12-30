"""People who build for gen3ou choose their inborn values at no cost, so they are no gene there. As one, they took a fifth of the changes in two recorded runs, and after 120 generations the
Pokémon still missed 23 of 186 points. Only Hidden Power, whose type follows from these values, leaves something to choose. In the game itself they stay luck, so they stay a gene there."""

import numpy as np
import pytest

from pokemon.evolve import battles
from pokemon.evolve.universe import STATS, Universe

pytestmark = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir(), reason="Requires frontier-setup"
)
FULL = dict.fromkeys(STATS, 31)


@pytest.fixture(scope="module")
def u():
    return Universe("emerald", 6, "gen3ou")


def swampert(moves, ivs):
    return dict(name="", species="Swampert", moves=moves, item="Leftovers", ability="Torrent", nature="Relaxed", evs=dict.fromkeys(STATS, 84), ivs=ivs, gender="M", level=100, shiny=False)  # fmt: skip


PLAIN = ["earthquake", "surf", "icebeam", "protect"]
HIDDEN = ["earthquake", "surf", "icebeam", "hiddenpower"]


def fair(m):
    return min(m["ivs"].values()) >= 30 if "hiddenpower" in m["moves"] else m["ivs"] == FULL


def test_every_newborn_has_all_that_is_free(u):
    rng = np.random.default_rng(1)
    some = [u.member(rng) for _ in range(150)]
    assert any("hiddenpower" in m["moves"] for m in some)
    assert all(fair(m) for m in some)


def test_no_change_is_spent_on_inborn_values_without_hidden_power(u):
    rng, m = np.random.default_rng(2), swampert(PLAIN, FULL)
    others = [swampert(HIDDEN, u.hidden["Grass"])]
    came = [u.vary(rng, m, others) for _ in range(300)]
    assert "ivs" not in {part for _, part, _ in came}
    assert all(fair(x) for x, *_ in came)


def test_hidden_power_can_take_every_type_the_game_has(u):
    rng, m, seen = np.random.default_rng(3), swampert(HIDDEN, u.hidden["Grass"]), set()
    for _ in range(3000):
        new, part, _ = u.vary(rng, m)
        assert fair(new)
        if part == "ivs":
            assert u.kind(new["ivs"]) != u.kind(m["ivs"])
            seen.add(u.kind(new["ivs"]))
            assert not u.faults(new)
    # All types of the third generation but Normal, and not Grass, which it has.
    assert seen == {*"Fighting Flying Poison Ground Rock Bug Ghost Steel Fire Water Electric Psychic Ice Dragon Dark".split()}  # fmt: skip


def test_the_simulator_agrees_on_the_type_and_full_power(u):
    import json
    import subprocess

    code = 'const {Dex} = require(process.argv[1]); console.log(JSON.stringify(JSON.parse(process.argv[2]).map(x => Dex.mod("gen3").getHiddenPower(x))))'
    out = subprocess.run(["node", "-e", code, str(battles.DEPS / "showdown/dist/sim"), json.dumps([*u.hidden.values()])], capture_output=True, text=True, check=True)  # fmt: skip
    assert [(x["type"], x["power"]) for x in json.loads(out.stdout)] == [(k, 70) for k in u.hidden]


def test_borrowed_hidden_power_brings_its_type(u):
    rng, m = np.random.default_rng(4), swampert(PLAIN, FULL)
    others = [swampert(HIDDEN, u.hidden["Grass"])]
    got = [x for x, part, of in (u.vary(rng, m, others) for _ in range(600)) if of == 0 and "hiddenpower" in x["moves"]]  # fmt: skip
    assert got and all(u.kind(x["ivs"]) == "Grass" for x in got)


def test_a_child_gets_the_type_from_the_parent_with_the_move(u):
    rng = np.random.default_rng(5)
    a, b = swampert(PLAIN, FULL), swampert(HIDDEN, u.hidden["Grass"])
    kids = [u.blend(rng, *pair) for pair in ((a, b), (b, a)) for _ in range(40)]
    assert {"hiddenpower" in k["moves"] for k in kids} == {True, False}
    assert all(u.kind(k["ivs"]) == "Grass" if "hiddenpower" in k["moves"] else k["ivs"] == FULL for k in kids)  # fmt: skip


def test_children_of_older_teams_are_put_right_and_keep_their_type(u):
    rng, poor = np.random.default_rng(6), dict(hp=3, atk=9, spe=2) | {"def": 7, "spa": 5, "spd": 8}
    for moves in (PLAIN, HIDDEN):
        m = swampert(moves, poor)
        new = u.blend(rng, m, m)
        assert fair(new)
        assert "hiddenpower" not in moves or u.kind(new["ivs"]) == u.kind(poor)


def test_in_the_game_itself_they_stay_a_gene():
    rng, own = np.random.default_rng(7), Universe("emerald", 6)
    m = own.member(rng)
    assert m["ivs"] != FULL
    assert "ivs" in {own.vary(rng, m)[1] for _ in range(100)}

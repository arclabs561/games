"""Belief programs: what they may do, what they learn, and that no asked result reaches a forecast."""

import importlib.util
import re

import numpy as np
import pytest

HAS_NUMPYRO = importlib.util.find_spec("numpyro") is not None
pytestmark = pytest.mark.skipif(not HAS_NUMPYRO, reason="NumPyro is not in this environment")

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
NAMES = [f"Mon{k}" for k in range(12)]
FACTS = dict(
    species=[dict(name=n, types=["Fire"], stats=dict.fromkeys(STATS, 80)) for n in NAMES],
    attacks=dict(hit=dict(power=80, type="Fire", stat="spa")),
    bends=dict(Hardy={}),
    chart=dict(Fire=dict(Fire=0.5)),
)
SPECIES = "def strength(t, belief):\n    return belief('species', t.names['species'], 0.5)[t.species].sum(1)\n"


def invented(seed: int, teams: int = 120, asked: int = 40) -> dict:
    """A run in which the first Pokemon is worth 1.5 in log-odds and every other nothing."""
    rng = np.random.default_rng(seed)
    some = {}
    for i in range(teams):
        who = rng.choice(12, 6, replace=False)
        rest = dict(moves=["hit"] * 4, item="x", ability="y", nature="Hardy")
        both = dict(evs=dict.fromkeys(STATS, 0), ivs=dict.fromkeys(STATS, 31))
        some[str(i)] = [dict(species=NAMES[k], **rest, **both) for k in who]
    foes = rng.normal(0, 0.5, 10)

    def play(i: int) -> list:
        good = 1.5 * any(m["species"] == "Mon0" for m in some[str(i)])
        chance = 1 / (1 + np.exp(-(good - foes)))
        return [[i, h, float(rng.random() < chance[h])] for h in range(10)]

    old = [row for i in range(teams - asked) for row in play(i)]
    return dict(teams=some, learn=old, ask=[row for i in range(teams - asked, teams) for row in play(i)])  # fmt: skip


def test_a_forecast_finds_the_good_pokemon_and_never_sees_the_results_it_is_asked_for():
    from pokemon.beliefs.model import Case, Fitter, World, chances, loss

    run = invented(1)
    world = World([run], FACTS)
    case = Case(world, run, run["learn"], run["ask"])
    fitter = Fitter(dict(species=SPECIES), humans=10)
    said = chances(case, fitter.run(case))
    blind = Fitter({}, humans=10)
    assert loss(said, case.came) < loss(chances(case, blind.run(case)), case.came) - 0.02
    has = (case.t.species[case.ask_who] == world.at["species"]["Mon0"]).any(1)
    assert said[has].mean() - said[~has].mean() == pytest.approx(0.32, abs=0.1)

    turned = Case(world, run, run["learn"], [[i, h, 1 - won] for i, h, won in run["ask"]])
    assert (chances(turned, fitter.run(turned)) == said).all()


def test_a_memory_tells_the_next_run_what_the_last_one_learned():
    from pokemon.beliefs.model import Case, Fitter, World

    first, second = invented(1), invented(2)
    world = World([first, second], FACTS)
    sources = dict(species=SPECIES)
    memory = Fitter(sources, humans=10).remember(Case(world, first, first["learn"], []))
    kept = {k: v[0] for k, v in memory["species/species"].items() if k}
    assert max(kept, key=lambda k: kept[k]) == "Mon0"
    # Next to no battles of its own: what it says of a Pokemon has to come from the memory.
    few = Case(world, second, second["learn"][:10], second["ask"])
    worth = lambda f: f.run(few)["species/species"].mean(0)  # noqa: E731
    assert worth(Fitter(sources, memory, humans=10))[0] > 0.7
    assert worth(Fitter(sources, humans=10))[0] < 0.5


@pytest.mark.parametrize(
    "line",
    [
        "import os",
        "from os import system",
        "import numpyro",
        "open('x')",
        "().__class__",
        "__import__('os')",
        "getattr(t, 'x')",
        "eval('1')",
    ],
)
def test_a_program_can_do_nothing_but_arithmetic(line):
    from pokemon.beliefs.model import program

    with pytest.raises((ValueError, ImportError, NameError)):
        program(f"def strength(t, belief):\n    return 0\n{line}\n")


def test_a_program_sees_what_a_move_does_and_how_likely():
    from pokemon.beliefs.model import World

    run = invented(1)
    world = World([run], FACTS | dict(effects=dict(hit=dict(burn=0.3))))
    t = world.teams(list(run["teams"].values())[:2])
    assert t.effects == ["burn"]
    assert t.effect.shape == (2, 6, 4, 1) and t.effect == pytest.approx(0.3)
    assert World([run], FACTS).teams(list(run["teams"].values())[:2]).effect.shape == (2, 6, 4, 0)


def test_an_answer_is_taken_apart_and_may_not_name_a_pokemon():
    from pokemon.beliefs.rewrite import change

    now = dict(species=SPECIES)
    reply = "WHY: pairs\nmatter.\nFILE: pairs.py\n```python\n" + SPECIES + "```"
    then, why = change(reply, now, {"Return", "Strength", "Mr. Mime"})
    assert (sorted(then), why) == (["pairs", "species"], "pairs matter.")
    assert change("WHY: weak.\nREMOVE: species.py", now, set())[0] == {}
    told = re.sub("'species', t", "'mr mime', t", reply)
    with pytest.raises(ValueError, match=r"Mr\. Mime"):
        change(told, now, {"Mr. Mime"})


def test_trust_goes_to_the_programs_that_were_right_and_never_looks_ahead():
    from pokemon.beliefs.mix import joined

    came = [np.array([1.0, 1.0, 1.0, 0.0] * 10)] * 3
    right, wrong = [np.full(40, 0.75)] * 3, [np.full(40, 0.2)] * 3
    ways = joined(np.array([wrong, right]), came)
    alone = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))
    # At the first point nothing is known of either, so both count the same.
    assert ways["record"][0] == pytest.approx(ways["equal"][0])
    assert ways["record"][2] == pytest.approx(alone, abs=1e-3)
    assert ways["best"][1] == pytest.approx(alone)
    # Another result at the last point changes nothing before it.
    later = joined(np.array([wrong, right]), [*came[:2], 1 - came[2]])
    assert later["record"][:2] == ways["record"][:2]

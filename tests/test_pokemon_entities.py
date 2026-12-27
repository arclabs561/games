import json
import shutil

import numpy as np
import pytest

from pokemon.evolve import battles, entities

pytestmark = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir() or not shutil.which("sandbox-exec"),
    reason="Requires frontier-setup and macOS",
)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    world = entities.run(out, seed=3, workers=2, generations=2, size=6, cups=2, games=("emerald",))
    return out, world


def test_an_entity_is_born_once_and_dies_once(run):
    _, world = run
    for e in world.all:
        lived = sorted(e["fit"])
        assert lived == list(range(e["born"], lived[-1] + 1))
        assert e["died"] in (None, lived[-1])
    for g in range(3):
        assert sum(g in e["fit"] for e in world.all) == 6


def test_a_child_has_genes_of_its_parents_or_a_logged_mutation(run):
    _, world = run
    kids = [e for e in world.all if e["parents"]]
    assert kids
    for e in kids:
        a, b = (world.all[i] for i in e["parents"])
        assert e["born"] - 1 in a["fit"] and e["born"] - 1 in b["fit"]
        u = world.games["emerald"]
        known = {u.number(m): m for p in (a, b) for m in p["teams"]["emerald"]}
        numbers = [u.number(m) for m in e["teams"]["emerald"]]
        assert len(set(numbers)) == 3
        assert len(set(numbers) - set(known)) <= ("emerald: new " in e["how"])
        assert not any(u.faults(m) for m in e["teams"]["emerald"])


def test_fitness_is_the_rounds_won(run):
    _, world = run
    # Five of six leave each knockout, so five matches are won in it.
    for g in range(3):
        assert sum(e["fit"].get(g, 0) for e in world.all) == pytest.approx(5)


def test_the_log_tells_every_life(run):
    out, world = run
    rows = [json.loads(x) for x in (out / "entities.jsonl").open()]
    assert [r["id"] for r in rows if r["event"] == "birth"] == [e["id"] for e in world.all]
    assert {r["id"] for r in rows if r["event"] == "death"} == {
        e["id"] for e in world.all if e["died"] is not None
    }


def test_those_that_got_further_have_more_children():
    rng = np.random.default_rng(0)
    fit = {1: 0.0, 2: 1.0, 3: 3.0}
    drawn = [entities.parents(rng, fit) for _ in range(2000)]
    count = {i: sum(i in p for p in drawn) for i in fit}
    assert count[3] > count[2] > count[1] > 0
    assert all(a != b for a, b in drawn)


def test_a_random_program_runs_and_two_differ(tmp_path):
    rng = np.random.default_rng(1)
    a, b = entities.program(rng), entities.program(rng)
    assert a != b
    w = entities.World(tmp_path, 1, 2, ("emerald",))
    assert w.works(a) and w.works(b)
    assert not w.works("module.exports = { act: () => 99 };")

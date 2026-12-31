import gzip
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from pokemon.evolve import (
    arena,
    author,
    battles,
    birth,
    blame,
    entities,
    forecast,
    grow,
    ideas,
    talk,
)
from pokemon.evolve.forecast import Forecast
from pokemon.evolve.record import Record, dump

pytestmark = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir() or not shutil.which("sandbox-exec"),
    reason="Requires frontier-setup and macOS",
)


def fact(v, k):
    return ["fact", v, k, 1]


def player(act, sends=("best", ("fact", "to", "hp", 1))):
    return json.loads(json.dumps(["player", ["number", 0.0], ["number", 0.0], act, sends]))


HIT, IDLE = (
    player(["best", fact("a", "damage")]),
    player(["best", ["-", ["number", 0.0], fact("a", "damage")]]),
)


@pytest.fixture(scope="module", autouse=True)
def fewer_battles_at_the_start():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(arena, "LOOK", 32)
        # `test_pokemon_blame.py` looks at what these are for.
        for k, v in dict(CLOSER=2, OF_EACH=1, MORE=2, LAST=1, AGAIN=2).items():
            m.setattr(blame, k, v)
        m.setattr(author, "LOOKED", 1)
        yield


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run") / "run"
    world = entities.run(out, seed=3, workers=2, generations=3, size=5, cups=2, islands=2)
    return out, world


def test_what_people_use_is_a_hint_that_fades(tmp_path, monkeypatch):
    of = dict(moves={"rest": 0.6, "protect": 0.5}, items={"leftovers": 1.0}, abilities={}, spreads={"Bold:252/0/252/0/0/0": 1.0})  # fmt: skip
    names = [*entities.Universe("emerald", 6, "gen3ou").species]
    (tmp_path / "usage.json").write_text(json.dumps(dict(pokemon=dict.fromkeys(names, of))))
    # How large the hint is in each generation, and how often a change asks what people have.
    size, asked, breed, habit = [], [], entities.World.breed, entities.Universe.habit

    def spy(w, *x):
        size.append(w.games["emerald"].hint)
        asked.append(0)
        return breed(w, *x)

    def count(u, *x):
        asked[-1] += 1
        return habit(u, *x)

    # Every child has a change, and always one of its team.
    monkeypatch.setitem(entities.birth.SETTINGS, "change", 1.0)
    monkeypatch.setitem(entities.birth.SETTINGS, "player", 0.0)
    monkeypatch.setattr(entities.World, "breed", spy)
    monkeypatch.setattr(entities.Universe, "habit", count)
    w = entities.run(tmp_path / "x", 6, 2, generations=4, size=6, cups=2, rules="gen3ou", usage=tmp_path / "usage.json")  # fmt: skip
    assert size == [1.0, 0.5, 0.0, 0.0]
    assert min(asked[:2]) > 0 == asked[2] == asked[3]
    assert w.record.settings["usage"] == "usage.json"


def test_an_entity_is_born_once_and_dies_once(run):
    _, world = run
    for e in world.all:
        lived = sorted(e["fit"])
        assert lived == list(range(e["born"], e["born"] + len(lived)))
        assert e["died"] is None or not lived or e["died"] == lived[-1]
    for g in range(4):
        assert sum(g in e["fit"] for e in world.all) == 10


def test_a_child_changes_in_its_player_or_its_team_but_never_in_both(run):
    _, world = run
    kids = [e for e in world.all if e["parents"]]
    assert kids
    for e in kids:
        assert e["mutation"]["kind"] == "none" or not e["team_mutation"]
        old = [world.all[i] for i in e["parents"]]
        u = world.games["emerald"]
        known = {u.number(m) for p in old for m in p["teams"]["emerald"]}
        numbers = {u.number(m) for m in e["teams"]["emerald"]}
        came = sum(
            x["kind"] == "new Pokémon" for x in e["birth"].get("team_changes", []) if x.get("kind")
        )
        assert len(numbers) == entities.TEAM and len(numbers - known) <= came


def test_fitness_is_the_mean_of_what_player_and_team_won(run):
    out, world = run
    for g in range(4):
        rows = [json.loads(x) for x in (out / "generations" / str(g) / "matches.jsonl").open()]
        for island in range(2):
            some = [r for r in rows if r["where"] == f"island{island}"]
            for c in json.loads((out / "generations" / str(g) / f"choice-island{island}.json").read_text()) if g < 3 else []:  # fmt: skip
                if c.get("died"):
                    continue
                won = [r for r in some if not r["even"]]
                as_player = sum(r["winner"] == c["id"] for r in won) / 2
                own = lambda r: next(b[f"{s}_team"] for b in r["blocks"][:1] for s in ("first", "second") if b[s] == r["winner"])  # noqa: E731  # fmt: skip
                as_team = sum(own(r) == c["id"] for r in won) / 2
                assert (as_player, as_team) == (c["as_player"], c["as_team"])
                assert world.all[c["id"]]["fit"][g] == (as_player + as_team) / 2


def test_a_program_that_cannot_be_read_is_an_error_and_no_loss(tmp_path):
    w = entities.World(tmp_path / "x", 1, 8, ("emerald",))
    team = {"emerald": w.games["emerald"].team(w.rng)}
    with pytest.raises(RuntimeError, match="No player is to blame"):
        w.arena.play([(w.out / "missing.js", team, "estimate", team, w.arena.seeds(1))])


def test_a_player_that_needs_too_much_work_is_never_born(tmp_path, monkeypatch):
    w = entities.World(tmp_path / "x", 1, 2, ("emerald",))
    slow = fact("i", "hp")
    for _ in range(12):
        slow = ["sum", "i", slow]
    slow, good = player(["best", ["+", slow, fact("a", "damage")]]), player(["best", fact("a", "damage")])  # fmt: skip
    assert [x is None for x in w.arena.chosen([slow, good])] == [True, False]
    a = w.born(good, {}, 0)
    whole = w.breeder.attempt
    monkeypatch.setattr(w.breeder, "attempt", lambda *x: whole(*x) | (dict(tree=slow) if w.rng.random() < 0.5 else {}))  # fmt: skip
    got = w.breeder.player(a, a, True, birth.SETTINGS, None, set())
    assert got["tree"] != slow and got["slow"] > 0
    # Nor does one begin.
    monkeypatch.setattr(entities, "DRAW", 2)
    w.size, trees = 2, [slow, good, good, slow, good, slow, good]
    monkeypatch.setattr(w.grower, "player", lambda: trees.pop(0))
    w.settle(entities.Island(0, "main", {}, []), 0)
    assert not trees and all(e["tree"] == good for e in w.all)


def test_two_that_never_attack_play_even(tmp_path):
    w = entities.World(tmp_path / "x", 1, 9, ("emerald",))
    # Four moves, as one alone is used up before the battle is stopped, and then they have to struggle.
    quiet = ["splash", "harden", "defensecurl", "growl"]
    idle = {"emerald": [m | dict(moves=quiet) for m in w.games["emerald"].team(w.rng)]}
    live = [w.born(w.grower.player(), idle, 0) for _ in range(2)]
    assert w.cups(live, 2, 0).fit == {0: 0, 1: 0}


def test_a_good_player_and_a_good_team_are_told_apart(tmp_path):
    w = entities.World(tmp_path / "x", 2, 8, ("emerald",))
    weak = [m | dict(moves=["return", "growl"], level=40) for m in w.games["emerald"].team(w.rng)]
    strong = [m | dict(level=60) for m in weak]
    a, b = w.born(HIT, {"emerald": weak}, 0), w.born(IDLE, {"emerald": strong}, 0)
    w.cups([a, b], 6, 0)
    assert a["skill"][0] > 65 and b["skill"][0] < 35
    c, d = w.born(HIT, {"emerald": weak}, 0), w.born(HIT, {"emerald": strong}, 0)
    came = w.cups([c, d], 6, 0)
    assert c["power"][0] < 35 and d["power"][0] > 65 and 30 < c["skill"][0] < 70
    # Whoever plays it, the strong team gets the credit.
    assert came.team[d["id"]] == 1 and came.player[d["id"]] < 1


def test_strength_as_fitness_has_the_spread_of_rounds_and_finds_the_good_player(tmp_path):
    w = entities.World(tmp_path / "x", 2, 5, ("emerald",), by="strength")
    live = [w.born(HIT if k == 0 else IDLE, {"emerald": w.games["emerald"].team(w.rng)}, 0) for k in range(4)]  # fmt: skip
    came = w.cups(live, 4, 0)
    play, team = came.player, came.team
    assert max(play, key=play.get) == 0  # ty: ignore[no-matching-overload]
    assert came.fit == {i: (play[i] + team[i]) / 2 for i in play}
    # As with rounds, one is won in each match that is not even.
    assert sum(play.values()) == pytest.approx(sum(not m["even"] for m in came.met) / 4)


def test_a_gene_that_is_known_to_help_spreads_from_one_entity(tmp_path):
    """The whole engine at once: if choosing, mating or the credit for player and team is broken, this good player does not take over."""
    w = entities.World(tmp_path / "x", 3, 4, ("emerald",))
    live = [w.born(HIT if k == 0 else IDLE, {"emerald": w.games["emerald"].team(w.rng)}, 0) for k in range(8)]  # fmt: skip
    now = birth.SETTINGS | {"change": 0.0}
    for g in range(4):
        came = w.cups(live, 4, g)
        play, team = came.player, came.team
        order = sorted(live, key=lambda e: -play[e["id"]] - team[e["id"]])
        mates = birth.Mates(w.rng, live, (play, team), 4.0)
        drawn = [mates.whole() for _ in range(6)]
        live = order[:2] + [w.born(**w.breeder.child(w.all, w.breeder.plan(w.all, *mates.two(), i, now), g + 1, live)) for i in drawn]  # ty: ignore[invalid-argument-type]  # fmt: skip
    assert sum(e["tree"] == HIT for e in live) >= 6
    assert w.breeder.alarms() == []


def test_an_alarm_sounds_when_changes_hardly_ever_happen(tmp_path):
    w = entities.World(tmp_path / "x", 1, 4, ("emerald",))
    w.breeder.meant.update(
        {("change", "tries"): 200, ("change", "expected"): 160, ("change", "done"): 2}
    )
    assert len(w.breeder.alarms()) == 1
    # Nor when the better ones are hardly ever chosen.
    some, worth = [dict(id=i) for i in range(10)], {i: float(i) for i in range(10)}
    lot_, best = ([dict(players=(some[a], some[b]), teams=(some[9], some[9]))] * 30 for a, b in ((2, 7), (9, 8)))  # fmt: skip
    w.breeder.chosen(best, (worth, worth), some)
    assert len(w.breeder.alarms()) == 1
    w.breeder.lead["players"].clear()
    w.breeder.chosen(lot_, (worth, worth), some)
    assert any(x.startswith("players: parents are only") for x in w.breeder.alarms())


def test_a_changed_child_chooses_otherwise_than_its_parents(tmp_path):
    w = entities.World(tmp_path / "x", 1, 5, ("emerald",))
    first = w.born(HIT, {"emerald": w.games["emerald"].team(w.rng)}, 0)
    w.behave([first])
    now, taken = birth.SETTINGS | {"pair": 1.0, "change": 1.0, "player": 0.9}, {tuple(w.does[0])}
    kids = [w.born(**w.breeder.child(w.all, w.breeder.plan(w.all, (0, 0), (0, 0), 0, now), 1, [first], None, taken)) for _ in range(12)]  # fmt: skip
    w.behave(kids)
    changed = [k for k in kids if k["mutation"]["kind"] != "none"]
    assert len(changed) > 6 and all(k["differs"][0] > 0 for k in changed)
    # Nor like each other.
    assert len({tuple(w.does[k["id"]]) for k in changed}) == len(changed)


def turned_round(self, *asked, play=arena.Arena.play, **how):
    rows, samples = play(self, *asked, **how)
    return [np.array([1, 0]) - x * [1, 1] for x in rows], samples


def test_luck_does_not_look_at_results(tmp_path):
    """The same run with all results turned round has the same families, or the control would not be one."""
    families = []
    for turned in (False, True):
        with pytest.MonkeyPatch.context() as m:
            if turned:
                m.setattr(arena.Arena, "play", turned_round)
            w = entities.run(tmp_path / str(turned), 7, 2, generations=2, size=6, cups=2, luck=True)
        families.append([(e["parents"], e["died"], e["shown"]) for e in w.all])
    assert families[0] == families[1]
    with pytest.raises(ValueError, match="one island"):
        entities.run(tmp_path / "y", 7, 1, luck=True, islands=2)


def test_each_island_does_what_it_is_for(tmp_path):
    roles = ("main", "challengers", "young", "gold")
    w = entities.run(tmp_path / "x", 3, 2, generations=3, size=5, cups=2, islands=roles, games=("emerald", "gold"))  # fmt: skip
    rows = {g: [json.loads(x) for x in (tmp_path / f"x/generations/{g}/matches.jsonl").open()] for g in range(4)}  # fmt: skip
    on = lambda g, i: [r for r in rows[g] if r["where"] == f"island{i}"]  # noqa: E731
    for g in range(4):
        # Every challenger plays a champion of the main island twice, and nobody else.
        met = on(g, 1)
        assert len(met) == 10 and {r["round"] for r in met} == {0}
        for r in met:
            assert w.all[r["a"]]["island"] == 1 and w.all[r["b"]]["island"] == 0
        for r in [r for r in on(g, 3) if r["battle"]]:
            assert json.loads((tmp_path / f"x/generations/{g}" / r["battle"]).read_text())["rules"] == w.games["gold"].rules  # fmt: skip
    (met,) = map(json.loads, (tmp_path / "x/meetings.jsonl").open())
    assert sorted((m["of"], m["to"]) for m in met["moves"]) == [(1, 0), (2, 0), (3, 0)]
    # After the meeting the young island has only new blood.
    young = [e for e in w.all if e["island"] == 2 and 3 in e["fit"]]
    assert len(young) == 5 and all(e["born"] == 3 and not e["parents"] for e in young)
    assert w.all[json.loads((tmp_path / "x/winner.json").read_text())["entity"]]["island"] == 0
    with pytest.raises(ValueError, match="the first one main"):
        entities.run(tmp_path / "y", 1, 1, islands=("challengers", "main"))


def test_mated_teams_keep_places_and_have_only_what_the_parents_had(tmp_path):
    w = entities.World(tmp_path / "x", 1, 2, ("emerald",))
    number = w.games["emerald"].number
    a, b = (w.games["emerald"].team(w.rng) for _ in range(2))
    kids = [w.breeder.team("emerald", a, b) for _ in range(100)]
    for k in kids:
        assert len({number(m) for m in k}) == 6
        come = [m for m, x in zip(k, a, strict=True) if m != x]
        assert 1 <= len(come) <= 3 and all(m in b for m in come)
    # Two of six change places on average, so the first one stays in two of three.
    assert 50 < sum(k[0] == a[0] for k in kids) < 85
    begins = [w.breeder.vary("emerald", a, [], k) for k in ["begins", "new part"] * 10]
    assert [step["kind"] for *_, step in begins] == ["begins", "new part"] * 10


def lot(count, dead=()):
    return [dict(id=i, died=0 if i in dead else None) for i in range(count)]  # fmt: skip


def test_a_kind_does_not_get_more_children_by_being_many(monkeypatch):
    # Seven are the same and one is another kind. All did equally well, so both kinds should get as many children.
    near = np.eye(8)
    near[:7, :7] = 1
    even = dict.fromkeys(range(8), 1.0)
    first = lambda *a: birth.Mates(np.random.default_rng(0), *a).chances()  # noqa: E731
    for x in first(lot(8), (even, even), 4.0, (near, near)).values():
        assert x[7] == pytest.approx(0.5)
    for x in first(lot(8), (even, even), 4.0).values():
        assert x[7] == pytest.approx(1 / 8)
    # The dead take nothing away from the living: with six of the seven dead, both kinds are as rare.
    x = first(lot(8, dead=range(6)), (even, even), 4.0, (near, near))["team"]
    assert x[6] == pytest.approx(x[7])


def test_the_better_are_parents_also_when_all_differ_by_little():
    rng = np.random.default_rng(1)
    some, good = lot(200), rng.normal(size=200)
    for spread in (0.2, 0.9):
        worth = dict(enumerate(spread * good))
        mates = birth.Mates(rng, some, (worth, worth), 4.0)
        drawn = [i for _ in range(300) for i in mates.two()[0]]
        # Of a bell curve, 4 times as likely for each spread more moves the mean by log(4) spreads.
        assert np.mean(good[drawn]) == pytest.approx(np.log(4), abs=0.35)


def test_only_the_best_are_parents_however_many_have_lived():
    rng = np.random.default_rng(0)
    some = [dict(id=i, died=None if i > 990 else 0) for i in range(1000)]
    good = {i: float(x) for i, x in enumerate(rng.permutation(1000) / 200)}
    mates = birth.Mates(rng, some, (good, good), 4, most=20)
    best = sorted(good, key=good.get)[-20:]  # ty: ignore[no-matching-overload]
    assert all({i for i, x in enumerate(c) if x > 0} == {*best} for c in mates.chances().values())
    assert all({*pair} <= {*best} for _ in range(50) for pair in mates.two())
    assert mates.whole() in best


def test_the_chosen_are_good_and_different():
    # Ten that are nearly one, a little better than two others.
    good = np.array([3.0] * 10 + [2.0, 1.8, -9.0])
    near = np.eye(13)
    near[:10, :10] = 1
    assert {*birth.varied(good, near, 5)} >= {10, 11} and 12 not in birth.varied(good, near, 5)
    assert birth.varied(good, near * 0, 5).tolist() == [0, 1, 2, 3, 4]
    some = [dict(id=i, died=None if i % 2 else 0) for i in range(13)]
    worth = dict(enumerate(good.tolist()))
    mates = birth.Mates(np.random.default_rng(0), some, (worth, worth), 4, (near, near), most=7)
    assert {i for i, x in enumerate(mates.chances()["team"]) if x > 0} >= {10, 11}
    # Only the living can live on.
    assert mates.stay(3) == [1, 3, 5]


def test_a_player_is_one_parent_however_many_have_it():
    even = dict.fromkeys(range(8), 1.0)
    same = {i: min(i, 1) for i in range(8)}
    mates = birth.Mates(np.random.default_rng(0), lot(8), (even, even), 4.0, None, same)
    chances = mates.chances()
    assert chances["player"][:2].tolist() == [0.5, 0.5] and chances["team"][7] == pytest.approx(1 / 8)  # fmt: skip
    assert all({*mates.two()[0]} == {0, 1} for _ in range(20))
    # With nobody else it is its own mate.
    alone = birth.Mates(np.random.default_rng(0), lot(3), ({0: 1.0, 1: 1.0, 2: 1.0},) * 2, 4.0, None, dict.fromkeys(range(3), 0))  # ty: ignore[invalid-argument-type]  # fmt: skip
    assert alone.two()[0] == (0, 0)


def test_the_dead_can_be_parents(tmp_path):
    w = entities.run(tmp_path / "x", 4, 2, generations=3, size=6, cups=2)
    kids = [e for e in w.all if e["parents"]]
    # With so few some are born of the dead, and all of them have been in the run before.
    late = [e for e in kids if any(w.all[i]["died"] is not None and w.all[i]["died"] < e["born"] - 1 for i in e["parents"])]  # fmt: skip
    assert late and all(i < e["id"] for e in kids for i in e["parents"])
    rows = json.loads((tmp_path / "x/generations/2/choice-island0.json").read_text())
    assert any(r.get("died") for r in rows) and sum(r["chance"]["pair"] for r in rows) == pytest.approx(100, abs=12)  # fmt: skip


def test_player_and_team_each_come_from_parents_chosen_for_them(tmp_path):
    rng = np.random.default_rng(0)
    # 0 and 1 are the good players, 2 and 3 have the good teams.
    play, team = {0: 9.0, 1: 9.0, 2: 0.0, 3: 0.0}, {0: 0.0, 1: 0.0, 2: 9.0, 3: 9.0}
    mates = birth.Mates(rng, lot(4), (play, team), 4.0)
    drawn = [mates.two() for _ in range(100)]
    assert sum({*a} == {0, 1} and {*b} == {2, 3} for a, b in drawn) > 95
    w = entities.World(tmp_path / "x", 1, 2, ("emerald",))
    for tree in (HIT, HIT, IDLE, IDLE):
        w.born(tree, {"emerald": w.games["emerald"].team(w.rng)}, 0)["power"][0] = 50
    w.behave(w.all)
    now = birth.SETTINGS | {"pair": 0.0, "change": 0.0}
    number = w.games["emerald"].number
    for _ in range(10):
        e = w.breeder.child(w.all, w.breeder.plan(w.all, (0, 1), (2, 3), 0, now), 1, w.all)
        assert e["ways"] == now
        assert e["tree"] == HIT and (e["player_parents"], e["team_parents"]) == ([0, 1], [2, 3])
        assert {number(m) for m in e["teams"]["emerald"]} <= {number(m) for i in (2, 3) for m in w.all[i]["teams"]["emerald"]}  # fmt: skip


def branch(x, at):
    return branch(x[at[0]], at[1:]) if at else x


def test_a_child_can_be_worked_out_again_from_what_was_written_down(run):
    out, _ = run
    saved = {
        int(f.parent.name): json.loads(f.read_text()) for f in out.glob("entities/*/entity.json")
    }
    kids = [e for e in saved.values() if isinstance(e["birth"], dict) and "coins" in e["birth"]]
    changed = set()
    for e in kids:
        birth = e["birth"]
        # The player: the first parent, each difference that was taken from the second, tidied, then the change.
        mother, father = (saved[i]["tree"] for i in (e["player_parents"] * 2)[:2])
        tree = mother
        for x in e["genes"]:
            assert grow.show(branch(mother, x["at"])) == x["old"] and grow.show(branch(father, x["at"])) == x["new"]  # fmt: skip
            if x["fate"] == "taken":
                tree = grow.put(tree, x["at"], branch(father, x["at"])) if x["at"] else father
        assert grow.show(tree) == birth["mated"]
        tree = grow.simplify(tree)
        assert grow.show(tree) == birth["tidied"]
        # The best guess of those that were allowed was born.
        for tried in (birth["players_tried"], birth["teams_tried"]):
            (took,) = [x for x in tried if x["took"]]
            assert took["guess"] == max(x["guess"] for x in tried)
        if (took := e["mutation"])["kind"] != "none":
            assert [x["new"] for x in birth["players_tried"] if x["took"]] == [took["new"]]
            assert grow.show(branch(tree, took["at"])) == took["old"] and grow.show(branch(e["tree"], took["at"])) == took["new"]  # fmt: skip
            changed.add("player")
        else:
            assert grow.show(tree) == e["shown"]
        # The team: as it was mated, then the change.
        team = [*birth["teams_mated"]["emerald"]]
        for x in birth["team_changes"]:
            if x.get("kind") == "begins":
                i, j = x["places"]
                team[i], team[j] = team[j], team[i]
            elif x.get("kind") == "new Pokémon":
                assert team[x["place"]] == x["was"]
                team[x["place"]] = x["now"]
            elif x.get("kind") == "new part":
                key = "moves" if x["part"] == "move" else x["part"]
                assert team[x["place"]][key] == x["was"]
                team[x["place"]] = team[x["place"]] | {key: x["now"]}
            changed.add("team")
        assert team == e["teams"]["emerald"]
    assert changed == {"player", "team"}


def test_a_forecast_knows_players_that_choose_alike_and_teams_that_share(tmp_path):
    rng = np.random.default_rng(0)
    # Players 0 to 9 choose nearly alike and are good, 10 to 19 are another kind and bad. The team does not matter.
    kinds = rng.integers(0, 4, (3, 60))
    choices = {i: np.where(rng.random(60) < 0.05, 0, kinds[i // 10]).tolist() for i in range(22)}
    member = lambda n: dict(species=str(n), item="")  # noqa: E731
    teams = {i: {"emerald": [member(rng.integers(30)) for _ in range(6)]} for i in range(20)}
    rows = []
    for _ in range(150):
        a, b = rng.permutation(20)[:2].tolist()
        chance = 0.5 + 0.4 * ((a < 10) - (b < 10))
        # With any team, as otherwise nobody could tell player and team apart.
        x, y = rng.permutation(20)[:2].tolist()
        rows.append((a, x, b, y, int(rng.binomial(4, chance)), 4))
    ahead = Forecast(rows, choices, teams)
    new = [np.where(rng.random(60) < 0.05, 0, k).tolist() for k in kinds[:2]]
    (good, bad), doubt = ahead.players(new)
    assert good - bad > 1
    # Nobody chooses like this one, so it could be anything.
    _, strange = ahead.players([[9] * 60])
    # Between two kinds that are known there is less doubt, though how good both are together stays open.
    assert 2 * strange[0, 0] > 2.5 * (doubt[0, 0] + doubt[1, 1] - 2 * doubt[0, 1])
    # Teams of strangers with more health do better, and so will one with more health than any that has played.
    health = {i: {"emerald": [dict(species=f"{i}.{k}", hp=i / 10) for k in range(6)]} for i in range(20)}  # fmt: skip
    rows = [(0, a, 1, b, int(rng.binomial(4, 1 / (1 + np.exp((b - a) / 5)))), 4) for a, b in (rng.permutation(20)[:2].tolist() for _ in range(150))]  # fmt: skip
    new = [{"emerald": [dict(species=f"new{k}", hp=x) for k in range(6)]} for x in (0.0, 1.0, 3.0)]
    low, middle, high = Forecast(rows, choices, health, numbers=lambda t: [t["emerald"][0]["hp"]]).parties(new)[0]  # fmt: skip
    assert middle - low > 0.5 and high - middle > 1
    drawn = [forecast.draw(rng, np.array([good, bad]), doubt).argmax() for _ in range(200)]
    assert drawn.count(0) > 150  # ty: ignore[invalid-argument-type]


def test_the_forecast_picks_the_better_of_the_children_that_were_made(tmp_path):
    w = entities.World(tmp_path / "x", 1, 6, ("emerald",))
    mean = np.arange(12.0)
    n, marks = w.breeder.pick((mean, 1e-6 * np.eye(12)), 12)
    assert n == 11 and marks[10]["expected"] == 10
    blind = [w.breeder.pick(None, 2)[0] for _ in range(100)]
    assert 25 < blind.count(0) < 75 and blind.count(0) + blind.count(1) == 100


def test_a_child_is_chosen_among_players_that_all_choose_otherwise(tmp_path):
    w = entities.World(tmp_path / "x", 1, 6, ("emerald",))
    hit = w.born(player(["best", ["fact", "a", "damage", 1]]), {}, 0)
    w.behave([hit])
    taken = {tuple(w.does[hit["id"]])}
    for _ in range(4):
        # Most changes of this player do nothing, and none of those is offered.
        got = w.breeder.player(hit, hit, True, birth.SETTINGS, None, taken)
        # Twelve, or as many as there are among sixty.
        assert 5 < len(got["tried"]) <= 12 and got["alike"] > 0
        assert len(got["tried"]) == 12 or len(got["tried"]) + got["alike"] == 60
    # Whoever was born is taken as well.
    assert len(taken) == 5
    # Nothing is wrong with a player like its parent if the team is what changes.
    assert w.breeder.player(hit, hit, False, birth.SETTINGS, None, taken)["tree"] == hit["tree"]


def test_the_trace_names_everyone_and_repeats_nothing_wrong(run):
    out, world = run
    text = (out / "story.md").read_text()
    for e in world.all:
        assert f"### #{e['id']} is born" in text
        saved = json.loads((out / "entities" / str(e["id"]) / "entity.json").read_text())
        assert saved == json.loads(json.dumps(e))
        assert set(saved["children"]) == {k["id"] for k in world.all if e["id"] in k["parents"]}
    # The list of files is in the run, and nothing is there that it does not list.
    listed = (out / "README.md").read_text()
    assert all(f.name in listed for f in out.iterdir())
    text = (out / "positions.json").read_text()
    # One in a line, with an empty line between battles.
    assert len([x for x in text.splitlines() if x]) == sum(map(len, json.loads(text)))
    rows = [json.loads(x) for x in (out / "progress.jsonl").open()]
    for r in rows:
        live = [e["id"] for e in world.all if r["generation"] in e["fit"] and e["island"] == r["island"]]  # fmt: skip
        for k, marks in zip(("players", "teams"), world.ratings, strict=True):
            assert r[k]["mean"] <= r[k]["best"] and len(live) == 5 and {*live} <= {*marks}
        assert r["like_a_parent"] <= r["new_players"] and r["seconds"] > 0
    assert [(r["generation"], r["island"]) for r in rows] == [(g, i) for g in range(4) for i in range(2)]  # fmt: skip
    for r in rows:
        met = r["matches"]
        # Two knockouts of five and the guests, in which all but one lose a match.
        assert met["all"] == 2 * (4 + len(r["guests"])) == max(met.values())
        old = {e["id"] for e in world.all if {r["generation"], r["generation"] - 1} <= {*e["fit"]}}
        assert {*map(int, r["lived_on"])} <= old
    assert all(sum(len(r["lived_on"]) for r in rows if r["generation"] == g) == 2 * entities.STAY for g in range(1, 4))  # fmt: skip
    genes = json.loads((out / "genes.json").read_text())
    for x in genes["branches"][:20]:
        for g, now in x["generations"].items():
            assert now["carriers"] == [e["id"] for e in world.all if int(g) in e["fit"] and x["gene"] in e["shown"]]  # fmt: skip
    ratings = json.loads((out / "ratings.json").read_text())
    assert {*ratings["generations"]} == {*"0123"}
    assert {str(e["id"]) for e in world.all if e["fit"]} <= {*ratings["entities"]}
    winner = json.loads((out / "winner.json").read_text())
    assert winner["first_parents"][-1]["born"] == 0
    for b in winner["branches"]:
        if "..." not in b["branch"]:
            assert b["branch"] in world.all[b["entity"]]["shown"]
    assert len([*(out / "meetings.jsonl").open()]) == 1


def test_the_same_seed_gives_the_same_run_however_much_is_traced(tmp_path, monkeypatch):
    a = entities.run(tmp_path / "a", seed=5, workers=2, generations=1, size=4, cups=2, islands=1)
    monkeypatch.setattr(arena, "TRACED", 1)
    b = entities.run(tmp_path / "b", seed=5, workers=2, generations=1, size=4, cups=2, islands=1)
    count = lambda x: len([*x.out.glob("generations/*/battles/*.json")])  # noqa: E731
    assert count(a) < count(b)
    assert [e["shown"] for e in a.all] == [e["shown"] for e in b.all]
    assert [e["fit"] for e in a.all] == [e["fit"] for e in b.all]


def test_branches_of_a_model_enter_children_and_the_next_question_tells_how_they_did(tmp_path, monkeypatch):  # fmt: skip
    # Most children are changed ones of the best player, which has the place that the model was asked about.
    monkeypatch.setattr(birth, "SETTINGS", birth.SETTINGS | dict(pull=16.0, change=1.0, player=0.9))
    # The first child that is allowed, as ideas are tried first and these are no good.
    monkeypatch.setattr(
        birth.Breeder,
        "pick",
        lambda _self, _expected, count: (0, [{} for _ in range(count)]),
    )
    asked, read = [], []

    def say(text):
        asked.append(text)
        # A second question is about the place of the first.
        text = [x for x in asked if x.startswith("# Other branches")][-1]
        want, scope = (text.split(x)[1].split(".")[0] for x in ("It must give: ", "known in this place: "))  # fmt: skip
        # Blocks around the place may need any of the variables that are known there.
        need = [{"a": "a.damage", "m": "m.damage", "i": "i.hp", "j": "j.hp"}[x] for x in scope.split(", ") if x != "none"]  # fmt: skip
        if want == "action" and "a.damage" not in need:
            need.append("a.damage")
        numbers = []
        for k in range(5):
            x = f"(- {k}.1123 me.hp)"
            for y in need:
                x = f"(+ (* {y} {(-1) ** k * (k + 1)}.123) {x})"
            numbers.append(x)
        some = {"number": lambda k: numbers[k - 1], "yes or no": lambda k: f"(< 0 {numbers[k - 1]})", "action": lambda k: f"(best {numbers[k - 1]})"}  # fmt: skip
        good = "\n".join(f"BRANCH: {some[want](k)}" for k in range(1, 6))
        return f"{good}\nBRANCH: (best (best 1))\nBRANCH: (fly me.hp)"

    # With only twenty children, for a third of the seeds none has the place of an idea.
    w = entities.run(tmp_path / "x", 4, 2, generations=2, size=30, cups=1, islands=1, say=say, critic=lambda text: read.append(text) or "It is short.")  # fmt: skip
    ideas = [e for e in w.all if e.get("mutation", {}).get("kind") == "idea"]
    first = [x for x in asked if x.startswith("# Other branches")]
    assert len(first) == 2 and "Nothing yet." in first[0] and ideas
    # Two in each reply cannot be read, so the model was told and asked again.
    assert len(asked) == 4 and "fly" in asked[1]
    for e in ideas:
        assert e["mutation"]["new"] in e["shown"]
        # It went where the branch was that it was written for.
        assert any(e["mutation"]["old"] in x["shown"] for x in w.all if x["id"] < e["id"])
        if e["born"] == 1:
            assert e["mutation"]["new"] in first[1]
    # The critic read every prompt, reply and result.
    (text,) = read
    assert all(x in text for x in asked) and text.count("BRANCH: (fly me.hp)") == 4
    assert all(json.dumps(e["mutation"]["new"]) in text for e in ideas)
    assert (tmp_path / "x/critiques/2.md").read_text() == "It is short.\n"
    faults = json.loads((tmp_path / "x/generations/0/ideas/island0-ideas.json").read_text())["faults"]  # fmt: skip
    assert sum("fly" in x for x in faults) == 2


def test_a_place_for_a_model_matters_and_an_equal_branch_is_refused(tmp_path):
    w = entities.World(tmp_path / "x", 1, 6, ("emerald",))
    # The second arm can never be reached.
    tree = grow.parse(
        "(when (< (* 0 me.hp) 1) (best a.damage) (best (- 2 a.uses)))", w.grower.facts
    )
    e = w.born(player(tree), {"emerald": w.games["emerald"].team(w.rng)}, 0)
    w.behave([e])
    asked = []
    writer = ideas.Writer(lambda text: asked.append(text) or replies.pop(0), w.arena, w.grower)
    for _ in range(4):
        at, _, _, moved = writer.place(e["tree"])
        assert moved and at[:2] != (3, 3)
    replies = [
        "BRANCH: (best (* a.damage 2))\nBRANCH: (best a.uses)\nBRANCH: (best (* 3 a.uses))",
        "",
    ]
    writer.place = lambda _: ((3, 2), e["tree"][3][2], (), moved)  # ty: ignore[invalid-assignment]
    w.record.lost = lambda *_: ""  # ty: ignore[invalid-assignment]
    kept = writer.ask(w.all, e, 0)
    assert [grow.show(x) for _, x in kept] == ["(best a.uses)"]
    assert "the branch that is there now" in asked[1] and "another of your branches" in asked[1]
    assert "- (< (* 0 me.hp) 1) is true" in asked[0]
    # The number of a branch that is taken from the rating: more of it is worse.
    tree = player(["best", ["-", fact("a", "damage"), fact("a", "accuracy")]])
    text = writer.examples(tree, (3, 1, 2), fact("a", "accuracy"), [*range(40)])
    pairs = re.findall(r"rated (-?[\d.]+), and (-?[\d.]+) if", text)
    assert pairs and all(float(y) == pytest.approx(float(x) - 1, abs=0.011) for x, y in pairs)
    assert (
        "give[to,foe]" in text and "module.exports" not in asked[0] and "against[" not in asked[0]
    )


def test_a_program_that_breaks_a_rule_loses_from_either_seat(tmp_path):
    w = entities.World(tmp_path / "x", 1, 6, ("emerald",))
    teams = {"emerald": w.games["emerald"].team(w.rng)}
    good, bad = w.record.program(w.born(HIT, teams, 0)), w.out / "bad.js"
    bad.write_text("module.exports = { act: s => (s.turn > 1 ? 0.5 : 0) };")
    rows, _ = w.arena.play(
        [(good, teams, bad, teams, w.arena.seeds(2)), (bad, teams, good, teams, w.arena.seeds(2))]
    )
    assert (rows[0][:, 0] == 1).all() and (rows[1][:, 0] == 0).all()


def test_a_busy_computer_is_no_fault_of_a_program_and_ends_no_run(tmp_path, monkeypatch):
    w = entities.World(tmp_path / "x", 2, 6, ("emerald",))
    teams = {"emerald": w.games["emerald"].team(w.rng)}
    file, seeds = w.record.program(w.born(HIT, teams, 0)), w.arena.seeds(2)
    everything = lambda: (w.arena.fault(file), w.arena.choices([file] * 11), w.arena.play([(file, teams, file, teams, seeds)], shuffle=False)[0][0].tolist())  # noqa: E731  # fmt: skip
    calm, ask, limits = everything(), w.arena.workers.ask, []

    # At first there is no time at all, so that the process is really stopped in the middle of its work.
    def busy(asked, limit):
        limits.append(limit)
        return ask(asked, 0.001 if len(limits) % 2 else limit)

    monkeypatch.setattr(w.arena.workers, "ask", busy)
    assert everything() == calm and calm[0] is None
    assert limits == [60, 240, 60, 240, 120, 480]
    monkeypatch.setattr(w.arena.workers, "ask", lambda asked, limit: ask(asked, 0.001))
    with pytest.raises(RuntimeError, match="choices failed: Worker stopped"):
        w.arena.choices([file])


def test_a_program_that_breaks_loses_that_battle_only_and_its_writer_hears_why(tmp_path):
    w = entities.World(tmp_path / "x", 2, 6, ("emerald",), code=lambda: None)
    teams, rivals = ([w.games["emerald"].team(w.rng) for _ in range(12)] for _ in range(2))
    plain = "function act(s) { return 0; }\nmodule.exports = { act };\n"
    # It plays as the plain one does, until a battle gets to a turn that some never see.
    e, sound = (w.born([grow.CODE, x], {"emerald": teams[0]}, 0) for x in (plain.replace("return 0", "if (s.turn > 45) nosuch.thing; return 0"), plain))  # fmt: skip
    bad, good = map(w.record.program, (e, sound))
    seeds = w.arena.seeds(12)
    play = lambda a, b: w.arena.play([(a, {"emerald": teams}, b, {"emerald": rivals}, seeds)], shuffle=False)[0][0]  # noqa: E731  # fmt: skip
    first, second, whole = play(bad, good), play(good, bad), play(good, good)
    assert not w.arena.broke.get(plain.strip())
    count = w.arena.broke[grow.program(e["tree"]).strip()].total() / 2
    lost = (first == [0, -1]).all(1)
    assert 0 < count == lost.sum() < 12 and ((second == [1, 1]).all(1) == lost).all()
    assert (first[~lost] == whole[~lost]).all() and (second[~lost] == whole[~lost]).all()
    assert w.author
    asked = w.author.parent(e, "A", {})
    assert "nosuch is not defined" in asked and f"In {2 * count:.0f} of its battles" in asked
    assert "stopped with this error" not in w.author.parent(sound, "A", {})
    assert "nosuch is not defined" in (w.out / "story.md").read_text()


def test_settings_change_a_little_and_never_run_away():
    rng, now = np.random.default_rng(0), dict(birth.SETTINGS)
    for _ in range(300):
        now = birth.settings(rng, now)
        assert min(now.values()) >= birth.LEAST
        assert now["change"] <= 1 and now["pair"] <= 0.9
    assert now != birth.SETTINGS


def test_strengths_are_found_whoever_met_whom():
    rng = np.random.default_rng(2)
    play, team = rng.normal(0, 1, 10), rng.normal(0, 1, 10)
    rows = []
    for _ in range(200):
        p, q = rng.choice(10, 2, replace=False)
        x, y = ((p, q), (q, p))[rng.integers(2)]
        chance = 1 / (1 + np.exp(-(play[p] + team[x] - play[q] - team[y])))
        rows.append((int(p), int(x), int(q), int(y), int(rng.binomial(12, chance)), 12))
    found = arena.strengths(rows)
    for real, got in zip((play, team), found, strict=True):
        assert np.corrcoef(real, [got[i] for i in range(10)])[0, 1] > 0.95


def test_one_rating_over_generations_sees_progress_that_rounds_cannot():
    # Each generation is 1 better than the last, and only neighbours meet, so that within each meeting everything looks alike.
    rng = np.random.default_rng(0)
    rows = []
    for g in range(5):
        for a in range(4):
            for b in range(4):
                p, q = 4 * g + a, 4 * (g + 1) + b
                for x, y in ((p, q), (q, p)):
                    rows.append((p, x, q, y, int(rng.binomial(40, 1 / (1 + np.e))), 40))
    kin = {i: [i - 4] for i in range(4, 24)}
    skill, power = arena.strengths(rows, (kin, kin))
    means = [np.mean([skill[4 * g + k] for k in range(4)]) for g in range(6)]
    assert np.diff(means) == pytest.approx([1] * 5, abs=0.2)
    assert max(map(abs, power.values())) < 0.7


def test_a_replayed_battle_ends_like_the_one_in_the_match(run):
    out, _ = run
    for g in range(4):
        folder = out / "generations" / str(g)
        met = [*map(json.loads, (folder / "matches.jsonl").open())]
        traced = [m for m in met if m["battle"]]
        # Every final, and some of the others.
        last = {(m["where"], m["cup"]): m for m in met}
        assert all(m["battle"] for m in last.values()) and len(last) < len(traced) < len(met)
        assert {str(folder / m["battle"]) for m in traced} == {*map(str, folder.glob("battles/*"))}
        for m in traced:
            b = json.loads((folder / m["battle"]).read_text())
            won, lead = m["blocks"][0]["battles"][0]
            assert (b["won"], round(b["lead"], 2)) == (won, pytest.approx(lead, abs=0.01))
            for t in b["turns"]:
                for c in t["choices"]:
                    (pick,) = [x for x in c["options"] if x.get("picked")]
                    assert pick is c["options"][0] or pick["rated"] is not None


def test_teams_are_dealt_evenly():
    rng, live = np.random.default_rng(0), [{"id": k} for k in range(10)]
    dealt = arena.deal(rng, live, 6)
    for k in range(10):
        # Six different teams for a player, its own among them, and six different players for a team.
        assert len({d[k]["id"] for d in dealt}) == 6 and k in {d[k]["id"] for d in dealt}
        assert len({p for d in dealt for p, e in d.items() if e["id"] == k}) == 6
    assert len(arena.deal(rng, live, 23)) == 23


def test_duels_treat_everyone_alike(tmp_path, monkeypatch):
    class Coin(arena.Arena):
        """Battles are coins, and it is kept which player had which game."""

        seen: list

        def play(self, matches, *_args, **_kwargs):
            self.seen += [(e, game) for a, _, b, _, some in matches for e in (a, b) for game, _ in some]  # fmt: skip
            return [np.array([[self.rng.random() < 0.5, self.rng.normal()]]) for _ in matches], {n: {} for n in range(len(matches))}  # fmt: skip

    monkeypatch.setattr(Coin, "file", lambda _self, e: e["id"])
    monkeypatch.setattr(Coin, "replay", lambda *_: None)
    record = SimpleNamespace(tell=lambda *_: None, matches=lambda *_: None)
    everyone = [dict(id=i, teams={}) for i in range(18)]
    team = []
    for hosts in (13, 14):
        x = Coin(tmp_path, 1, np.random.default_rng(0), {"emerald": None, "gold": None}, record)  # ty: ignore[invalid-argument-type]
        x.seen = []
        live, guests = everyone[:hosts], tuple(everyone[14:])
        for _ in range(10):
            came = x.cups([*live, *guests], 6, 0, guests=guests, duels=True)
            # Nobody's team can win more than its one duel in each round of duels.
            team += [came.team[e["id"]] for e in live]
            assert max(team) <= 1
        # Even and odd numbers of challengers play both games.
        assert {(e["id"], g) for e in live for g in x.games} <= {*x.seen}
    assert 0.4 < np.mean(team) < 0.6


needs_humans = pytest.mark.skipif(not arena.HUMANS.is_file(), reason="Requires the human teams in ~/Data")  # fmt: skip


@needs_humans
def test_every_human_team_is_legal_and_has_six_different_pokemon():
    u = entities.Universe("emerald", 6)
    halves = [arena.human_teams(x) for x in ("training", "exam")]
    assert [len(x) for x in halves] == [arena.HALF] * 2
    for team in halves[0] + halves[1]:
        assert len({u.number(m) for m in team}) == 6
        assert [u.faults(m) for m in team] == [[]] * 6
    # Whoever learns with one half has not seen the teams of the other, nor any that are nearly the same.
    kinds = [[{m["species"] for m in t} for t in x] for x in halves]
    assert max(len(a & b) for a in kinds[0] for b in kinds[1]) <= arena.SHARE


@needs_humans
def test_coaches_lead_teams_in_sparring_and_are_nobodys_parents(tmp_path, monkeypatch):
    for k, v in dict(PACE=1, SPAR=6, TRIAL=5, LEADERS=2, RECENT=1).items():
        monkeypatch.setattr(entities, k, v)
    monkeypatch.setattr(arena, "LOOK", 32)
    count, learned = iter(range(2, 99)), []
    real = entities.Forecast
    monkeypatch.setattr(entities, "Forecast", lambda rows, *x: learned.append({r[0] for r in rows}) or real(rows, *x))  # fmt: skip

    def model():
        return lambda _: f'SEEN: ""\nCAUSE: a\nIDEA: b\nUNLESS: c\nCHANGE: x\nEXPECT: y\n```js\nfunction act(s) {{ return s.turn % {next(count)} % s.actions.length; }}\nmodule.exports = {{act}};\n```'  # fmt: skip

    coach = battles.HERE / "general/race.js"
    w = entities.run(tmp_path / "x", 3, 3, generations=2, size=4, cups=2, code=model, human=True, coaches=(coach,))  # fmt: skip
    (one,) = w.coaches
    assert one["tree"][1].strip() == coach.read_text().strip() and one["died"] == 0
    for g in range(3):
        led = Counter(row[0] for some in json.loads((w.out / f"generations/{g}/sparring.json").read_text()).values() for row in some)  # fmt: skip
        # Two of the run and the coach, a third each.
        assert len(led) == 3 and led[one["id"]] == sum(led.values()) / 3
    # The forecast of teams learns from its battles even when many were born since.
    assert all(one["id"] in who for who in learned[1::2])
    # But it lives nowhere, has no children, and its own team never plays or counts.
    assert not one["children"] and one["id"] not in w.ratings[0] and one["id"] not in w.ratings[1]
    assert not any(one["id"] in e["player_parents"] + e["team_parents"] for e in w.all)
    with pytest.raises(ValueError, match="Coaches"):
        entities.World(tmp_path / "y", 1, 1, coaches=(coach,))


@needs_humans
def test_looking_up_human_teams_leaves_no_process_behind():
    simulators = lambda: subprocess.run(["pgrep", "-P", str(os.getpid()), "-f", "tournament_worker"], capture_output=True, text=True).stdout.split()  # noqa: E731  # fmt: skip
    arena.human_teams("training")
    before = simulators()
    assert before and arena.human_teams("training", rules="gen3ou")
    assert simulators() == before


@needs_humans
def test_a_change_that_shows_only_in_good_play_is_no_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(arena, "LOOK", 32)
    w = entities.World(tmp_path / "x", 4, 5, size=5, rules="gen3ou", human=True)
    # Those that play by chance are stopped at turn 30, and good teams often need longer.
    plain = "function act(s) { return 0; }\nmodule.exports = { act };\n"
    late = plain.replace("return 0", "return s.turn > 30 ? s.actions.length - 1 : 0")
    does = w.arena.chosen([[grow.CODE, x] for x in (plain, late)])
    by_chance = sum(len(b) for b in json.loads(w.arena.positions.read_text())[:2])
    assert does[0] is not None and does[1] is not None
    assert does[0][:by_chance] == does[1][:by_chance] and does[0] != does[1]
    assert len(does[0]) == len(w.arena.forced) > 4 * by_chance


@needs_humans
def test_the_last_teams_are_like_none_that_choices_were_made_by_and_each_look_is_written_down(tmp_path, monkeypatch):  # fmt: skip
    monkeypatch.setattr(arena, "LOOKS", tmp_path / "looks.jsonl")
    with pytest.raises(ValueError, match="confirm"):
        arena.final_teams("")
    assert not arena.LOOKS.exists()
    last = arena.final_teams("to test the split itself")
    kind = lambda t: {m["species"] for m in t}  # noqa: E731
    used = [kind(t) for half in ("training", "exam") for t in arena.human_teams(half)]
    assert len(last) > 80 and max(len(kind(t) & x) for t in last for x in used) <= arena.SHARE
    u = entities.Universe("emerald", 6, "gen3ou")
    assert not any(u.referee.ask(job="legal", rules="gen3ou", team=t) for t in last)
    # Asking again gives the same teams, and both looks are known.
    assert arena.final_teams("to test the split again") == last
    assert [json.loads(x)["why"] for x in arena.LOOKS.open()] == ["to test the split itself", "to test the split again"]  # fmt: skip


def test_with_rules_of_showdown_teams_keep_its_bans_and_emerald_stays_as_it_is():
    free, strict = entities.Universe("emerald", 6), entities.Universe("emerald", 6, "gen3ou")
    assert (free.rules, free.level, strict.level) == ("gen3", 50, 100)

    # A species, an item, an ability and a move that these rules ban, and Emerald's tournament does not.
    def has(u):
        return ("Latios" in u.species, "Quick Claw" in u.items, "Sand Veil" in u.species.get("Sandslash", {"abilities": ()})["abilities"], "fissure" in u.species["Snorlax"]["moves"])  # fmt: skip

    assert has(free) == (True,) * 4
    assert has(strict) == (False,) * 4
    rng = np.random.default_rng(5)
    teams = [strict.team(rng) for _ in range(12)]
    teams += [[strict.vary(rng, m, t)[0] for m in t] for t in teams]
    assert not any(strict.referee.ask(job="legal", rules="gen3ou", team=t) for t in teams)
    latios = dict(name="", species="Latios", moves=["psychic"], item="", ability="Levitate", nature="Calm", evs=free.evs(rng), ivs=free.ivs(rng), gender="M", level=50, shiny=False)  # fmt: skip
    assert free.faults(latios) == []
    assert strict.faults(latios | dict(level=100)) != []


@needs_humans
def test_human_teams_under_showdowns_rules_are_legal_and_stay_in_their_half():
    u = entities.Universe("emerald", 6, "gen3ou")

    def kinds(some):
        return {tuple(sorted(m["species"] for m in t)) for t in some}

    for half in ("training", "exam"):
        some = arena.human_teams(half, rules="gen3ou")
        assert len(some) > 0.9 * arena.HALF
        assert kinds(some) <= kinds(arena.human_teams(half))
        assert not any(u.referee.ask(job="legal", rules="gen3ou", team=t) for t in some)
        assert {m["level"] for t in some for m in t} == {100}


def test_only_with_rules_of_showdown_a_second_foe_cannot_be_put_to_sleep():
    play = """
const {battles} = require(process.argv[1]), begin = battles(require(process.argv[2]));
const mon = (species, moves, spe) => ({name: species, species, moves, item: "", ability: species === "Breloom" ? "Effect Spore" : "Thick Fat", nature: "Serious", level: 100,
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}});
const out = ["gen3", "gen3ou"].map(rules => {
  const b = begin({rules, seed: [1, 2, 3, 4], team: [mon("Breloom", ["spore"], 252)], rival: [mon("Snorlax", ["splash"], 0), mon("Walrein", ["splash"], 0)]});
  b.makeChoices("move 1", "move 1"); b.makeChoices("move 1", "switch 2"); b.makeChoices("move 1", "move 1");
  return b.p2.pokemon.filter(p => p.status === "slp").length;
});
console.log(JSON.stringify(out));"""
    got = subprocess.run(["node", "-e", play, str(battles.HERE.parent / "match.js"), str(battles.DEPS / "showdown/dist/sim")], capture_output=True, text=True, check=True)  # fmt: skip
    assert json.loads(got.stdout) == [2, 1]


@needs_humans
def test_a_lost_battle_is_told_in_order_and_with_every_fact(tmp_path):
    boom = {"damage": 0.9, "spendsUser": True, "failsIfHit": True, "foeStats": {"defense": -1}}
    front = {"place": 0, "types": ["Water"], "hp": 1}
    mine = {"side": "b", "at": 0, "forced": False, "names": ["Mudkip", "Zubat"], "ours": front, "theirs": {**front, "place": 3, "status": "burn"}, "field": {"unseen": 2},
            "options": [{"move": "Explosion", **boom, "picked": True}, {"switch": "Pichu", "to": 4, "hp": 0.5, "deals": 0.2, "takes": 0}]}  # fmt: skip
    foe = {**mine, "side": "a", "names": ["Zubat", "Mudkip"], "options": [{"move": "Surf", "damage": 0.4, "picked": True}]}  # fmt: skip
    sent = {**mine, "at": 3, "forced": True, "options": [{**mine["options"][1], "picked": True}]}
    events = [
        {"what": "miss", "side": "a", "pokemon": "Zubat"},
        {"what": "damage", "side": "a", "pokemon": "Zubat", "was": 100, "health": 10},
        {"what": "faint", "side": "b", "pokemon": "Mudkip"},
        {"what": "switch", "side": "b", "pokemon": "Pichu", "health": 50},
        {"what": "cant", "side": "a", "pokemon": "Zubat", "why": "Focus Punch"},
    ]
    file = tmp_path / "b.json"
    turns = [{"turn": 1, "choices": [foe, mine, sent], "events": events}]
    file.write_text(json.dumps({"a": 5, "b": 7, "won": 1, "turns": turns}))
    told = Record.told(file, 7)
    # The foe's choice was written down first here, but nobody saw it before choosing.
    steps = ["Ours in front", "You could", "damage 0.9, spendsUser true, failsIfHit true, foeStats {defense: -1})  <- you chose this", "They choose", "Theirs 3 misses", "Theirs 3 100 -> 10%", "Ours 0 faints", "You had to send one in", "Ours 4 comes in", "Theirs 3 cannot move (was hit first)"]  # fmt: skip
    places = [told.find(x) for x in steps]
    assert -1 not in places and places == sorted(places)
    assert "status burn" in told and "unseen 2" in told and "They choose: move (damage 0.4)" in told
    assert not re.search("Mudkip|Zubat|Pichu|Explosion|Surf|Focus Punch", told)


def test_teams_spar_with_human_ones_and_programs_are_written_only_now_and_then(tmp_path, monkeypatch):  # fmt: skip
    monkeypatch.setattr(entities, "PACE", 2)
    monkeypatch.setattr(entities, "TRIAL", 2)
    monkeypatch.setattr(entities, "SPAR", 3)
    seen = []
    old = entities.Forecast.__init__
    monkeypatch.setattr(entities.Forecast, "__init__", lambda x, rows, does, teams, *more: (seen.append(teams), old(x, rows, does, teams, *more))[1])  # fmt: skip
    say = lambda: lambda text: f"SEEN: x\nCAUSE: a\nIDEA: b\nUNLESS: c\nCHANGE: y\nEXPECT: z\n```js\n// {len(text)}\nmodule.exports = {{act: s => (s.turn + {len(text)}) % s.actions.length}};\n```"  # noqa: E731  # fmt: skip
    w = entities.run(tmp_path / "x", 3, 2, generations=3, size=4, cups=4, code=say, human=True)
    asked = {f.parent.parent.name for f in w.out.glob("generations/*/written/*asked.md")}
    assert {"start", "0"} <= asked <= {"start", "0", "2"}
    # Children of the quick generations have the player of their first parent.
    for e in w.all:
        if e["born"] == 2:
            assert w.same[e["id"]] == w.same[e["player_parents"][0]]
    # In a sparring battle the same player leads both teams, and it only counts for teams.
    spar = [r for r in w.rows if r[3] < 0 <= r[1]]
    assert len(spar) == 4 * 4 * 3 and all(r[0] == r[2] for r in spar)
    told = [json.loads(f.read_text()) for f in w.out.glob("generations/*/sparring.json")]
    assert sum(len(x) for t in told for x in t.values()) == len(spar)
    # Every battle is kept with what plays it again, those with human teams too, and some of these are written out.
    rows = [(k, json.loads(x)) for k, x in enumerate(gzip.open(w.out / "generations/1/played.jsonl.gz", "rt"))]  # fmt: skip
    met = [json.loads(x) for x in (w.out / "generations/1/matches.jsonl").open()]
    known = sum(len(b["battles"]) for m in met for b in m["blocks"]) + 4 * 3
    assert sum(len(x["got"]) for _, x in rows) == known
    human = next((k, x) for k, x in rows if isinstance(x["who"][3], list))
    assert human[1]["who"][3][0] < 0
    for line, x in (rows[0], human):
        shown = arena.again(w.out, 1, line)
        assert shown["won"] == x["got"][0][0] and len(shown["turns"]) >= 1
    assert [*w.out.glob("generations/1/battles/sparring-*.json")]
    # Random teams are worse than human ones, and those are at 0.
    assert np.mean([*w.ratings[1].values()]) < 0
    by_player, by_team = arena.apart(w.rows)
    assert not {*spar} & {*by_player} and {*spar} <= {*by_team}
    # The forecast knows how good human teams are, but not who is in them.
    human = {m["species"] for t in arena.human_teams("training") for m in t}
    lent = [t for teams in seen for i, t in teams.items() if i < 0]
    assert lent and not any(m["species"] in human or "moves" in m for t in lent for m in t["emerald"])  # fmt: skip


def test_equal_players_and_teams_get_equal_results(run):
    """Whoever is compared has the same opponents and the same luck, so that only what it does makes a difference."""
    _, world = run
    lent: tuple[dict, ...] = tuple(dict(id=-1 - k, teams={"emerald": t}) for k, t in enumerate(arena.human_teams("training")[:9]))  # fmt: skip
    (a, b, c), it = world.all[:3], world.arena
    twin = world.born(a["tree"], a["teams"], 0)
    size = len(a["teams"]["emerald"])
    lent = tuple(x | dict(teams={"emerald": x["teams"]["emerald"][:size]}) for x in lent)
    rows = it.trial([a, b, twin], [c], lent, 6, 99, "trial")
    assert len(rows) == 6 * 3 * 4
    of = lambda e: [(x, y, won) for p, x, _, y, won, _ in rows if p == e["id"]]  # noqa: E731
    assert of(a) == of(twin) != of(b)
    rows, met = it.spar([a, b, twin], [a, c], lent, 6, 99)
    # Two players lead each team three times, all against the same teams.
    assert Counter((r[0], r[1]) for r in rows) == {(p["id"], e["id"]): 3 for p in (a, c) for e in (a, b, twin)}  # fmt: skip
    assert [x[:2] for x in met[a["id"]]] == [x[:2] for x in met[b["id"]]]


def test_in_rounds_everyone_plays_each_time_with_another_random_team(run):
    _, world = run
    live = world.all[:9]
    came = world.arena.cups(live, 4, "rounds", rounds=True)
    ids = {e["id"] for e in live}
    teams = {i: [] for i in ids}
    for k in range(4):
        met = [m for m in came.met if m["cup"] == k]
        # With nine, one has a bye in each round. Nobody is out.
        assert len(met) == 4 and len({i for m in met for i in (m["a"], m["b"])}) == 8
        for m in met:
            teams[m["a"]].append(m["blocks"][0]["first_team"])
            teams[m["b"]].append(m["blocks"][0]["second_team"])
    # Never its own team, and never one twice.
    assert all(i not in x and len({*x}) == len(x) for i, x in teams.items())


def test_the_best_teams_of_a_run_are_told_by_new_battles_that_are_the_same_for_all(tmp_path, monkeypatch):  # fmt: skip
    monkeypatch.setattr(entities, "FINALS", 12)
    w = entities.run(tmp_path / "x", 2, 2, generations=1, size=4, cups=2, human=True)
    live = {e["id"]: e for e in w.islands[0].live}
    told = json.loads((tmp_path / "x/best.json").read_text())
    assert {x["entity"] for x in told["teams"]} == {*live} and told["led_by"] in live
    assert all(x["teams"] == live[x["entity"]]["teams"] for x in told["teams"])
    assert [x["won"] for x in told["teams"]] == sorted((x["won"] for x in told["teams"]), reverse=True)  # fmt: skip
    # A team that people built is far better than the same one with a move that does nothing, whatever the ratings of the run say.
    good: dict = w.lent[0] | dict(id=1)
    bad = dict(id=2, teams={"emerald": [m | dict(moves=["splash"]) for m in good["teams"]["emerald"]]})  # fmt: skip
    leader, twin = w.islands[0].live[0], good | dict(id=3)
    won = w.arena.finals([bad, good, twin], leader, w.lent, 12)
    assert won[2] < 20 < won[1] == won[3]


def test_human_teams_are_played_with_but_never_bred(tmp_path, monkeypatch):
    monkeypatch.setattr(entities, "TRIAL", 5)
    monkeypatch.setattr(entities, "SPAR", 16)
    w = entities.run(tmp_path / "x", 2, 2, generations=2, size=6, cups=4, human=True)
    rows = [json.loads(x) for g in range(3) for x in (tmp_path / f"x/generations/{g}/matches.jsonl").open()]  # fmt: skip
    of = [{b[f"{s}_team"] < 0 for b in m["blocks"] for s in ("first", "second")} for m in rows]
    # Each player has a trial when it is new, all of it with human teams, and of the knockouts half.
    trial = [m for m in rows if m["where"].endswith("trial")]
    count = Counter(w.same[m["a"]] for m in trial)
    # It meets everybody else that is asked, but not itself.
    assert {w.same[e["id"]] for e in w.all if e["fit"]} == {*count} and min(count.values()) >= 4
    assert not any(w.same[m["a"]] == w.same[m["b"]] for m in trial)
    # All who are tried at the same time have the same contests.
    for g in range(3):
        now = [json.loads(x) for x in (tmp_path / f"x/generations/{g}/matches.jsonl").open()]
        for cup in {m["cup"] for m in now if m in trial}:
            some = [m for m in now if m in trial and m["cup"] == cup]
            assert len({m["b"] for m in some}) == 1 and len({m["blocks"][0]["first_team"] for m in some}) == 1  # fmt: skip
    assert all(m["blocks"][0]["first_team"] < 0 for m in trial)
    of = [x for m, x in zip(rows, of, strict=True) if m not in trial]
    rows = [m for m in rows if m not in trial]
    # In half of the knockouts everybody has one, and in the others nobody.
    assert [len(x) for x in of] == [1] * len(rows)
    assert {m["cup"] for m, x in zip(rows, of, strict=True) if x == {True}} == {2, 3}
    training = {json.dumps(m, sort_keys=True) for t in arena.human_teams("training") for m in t}
    for e in w.all:
        assert min([e["id"], *e["team_parents"], *e["player_parents"]]) >= 0
        assert not training & {json.dumps(m, sort_keys=True) for m in e["teams"]["emerald"]}
    # Rounds with human teams count for players and the others for teams.
    live = w.islands[0].live
    came = w.cups(live, 4, 9)
    assert set(came.player) == set(came.team) == {e["id"] for e in live}
    lent = {e["id"]: 0 for e in live}
    for m in came.met:
        lent[m["winner"]] += (m["blocks"][0]["first_team"] < 0) and not m["even"]
    assert came.player == {i: n / 2 for i, n in lent.items()}


def test_players_are_judged_with_human_teams_and_teams_without():
    # Player 0 wins with human teams and loses with others, and team 1 the other way round.
    rows = [(0, -1, 1, -2, 9, 10), (0, 0, 1, 1, 1, 10)]
    of_players, of_teams = arena.apart(rows)
    skill, power = arena.strengths(of_players)[0], arena.strengths(of_teams)[1]
    assert skill[0] > skill[1] and power[0] < power[1]
    assert arena.apart(rows[1:]) == (rows[1:], rows[1:])


@needs_humans
def test_the_hard_exam_has_the_same_contests_for_everyone(run, monkeypatch):
    _, world = run
    seen = []

    def play(matches, **how):
        # `play` would otherwise draw the order of moves anew for every match.
        assert how["shuffle"] is False
        seen.extend(matches)
        return [np.zeros((len(m[4]), 2)) for m in matches], {}

    monkeypatch.setattr(world.arena, "play", play)
    u = entities.Universe("emerald", 6)
    some = [dict(id=i, teams={"emerald": u.team(np.random.default_rng(i))}) for i in (0, 1)]
    monkeypatch.setattr(world.arena, "file", lambda e: f"player{e['id']}")
    monkeypatch.setitem(world.arena.games, "emerald", u)
    for e in (some[0], some[1], some[0]):
        world.arena.rng.random()
        world.arena.exam_humans([e], "estimate", count=8)
    first, other, again = (seen[k : k + 3] for k in (0, 3, 6))
    assert first == again
    # Only who is examined differs: the opponents, their teams and the dice are the same.
    assert [m[2:] for m in first] == [m[2:] for m in other]
    assert first[0][1] == other[0][1]


def test_in_the_exam_two_teams_meet_twice_changed_over(run, monkeypatch):
    _, world = run
    seen = []

    def play(matches, **_):
        seen.extend(matches)
        return [np.zeros((len(m[4]), 2)) for m in matches], {}

    monkeypatch.setattr(world.arena, "play", play)
    world.arena.exam([world.all[0]], "estimate", count=8)
    ((_, mine, _, foes, _), *_) = seen
    for g in world.games:
        assert mine[g][::2] == foes[g][1::2] and mine[g][1::2] == foes[g][::2] != mine[g][::2]


def test_only_a_few_children_get_a_new_program_and_copies_share_what_is_known(tmp_path, monkeypatch):  # fmt: skip
    monkeypatch.setattr(entities, "WRITERS", 2)
    count = iter(range(2, 99))

    def model():
        return lambda _: f'SEEN: ""\nCAUSE: a\nIDEA: b\nUNLESS: c\nCHANGE: x\nEXPECT: y\n```js\nfunction act(s) {{ return s.turn % {next(count)} % s.actions.length; }}\nmodule.exports = {{act}};\n```'  # fmt: skip

    w = entities.run(tmp_path / "x", 3, 2, generations=2, size=9, cups=2, code=model)
    assert len({e["tree"][1] for e in w.all if e["born"] == 0}) == 4
    # Unless told otherwise, a question shows single choices and never whole battles, which cost four times as much.
    asked = [f.read_text() for f in w.out.glob("generations/*/written/*child*-asked.md")]
    assert any("# Choices that cost it battles" in x for x in asked)
    assert not any("## A battle that it lost to #" in x for x in asked)
    for g in (1, 2):
        kids = [e for e in w.all if e["born"] == g]
        still = [e for e in kids if e["mutation"]["kind"] == "none"]
        # Two live on, and two of the others may get a new program.
        assert len(kids) == 7 and len(still) >= 5
        assert all(e["tree"] == w.all[e["player_parents"][0]]["tree"] for e in still)
        assert sum(e["teams"] != w.all[e["team_parents"][0]]["teams"] for e in still) >= 1
    skill = w.ratings[0]
    for e in w.all:
        same = [x for x in w.all if x["tree"] == e["tree"]]
        assert len({w.same[x["id"]] for x in same}) == 1
        assert len({skill[x["id"]] for x in same if x["id"] in skill}) <= 1


def test_the_money_for_new_programs_has_a_limit_and_evolution_goes_on_without(tmp_path, monkeypatch):  # fmt: skip
    monkeypatch.setattr(entities, "PACE", 1)
    count, paid = iter(range(2, 99)), []

    def model():
        def say(_):
            paid.append(0.02)
            if len(paid) == 6:
                raise talk.NoReplyError("no answer")
            say.used = dict(dollars=0.02)  # ty: ignore[missing-attribute]
            return f'SEEN: ""\nCAUSE: a\nIDEA: b\nUNLESS: c\nCHANGE: x\nEXPECT: y\n```js\nfunction act(s) {{ return s.turn % {next(count)} % s.actions.length; }}\nmodule.exports = {{act}};\n```'  # fmt: skip

        say.used = {}  # ty: ignore[missing-attribute]
        return say

    # Four programs at the beginning cost 0.08, so with 0.03 held back only a few more can be paid for.
    w = entities.run(tmp_path / "x", 3, 2, generations=3, size=4, cups=2, code=model, dollars=0.135)
    # The reply that never came counts as much as was held back for it.
    assert w.author
    assert w.author.purse.dollars == pytest.approx(0.02 * (len(paid) - 1) + 0.03)
    assert 4 < len(paid) and w.author.purse.dollars <= 0.135 < w.author.purse.dollars + author.HELD
    late = [e for e in w.all if e["born"] == 3]
    assert late and all(e["mutation"]["kind"] == "none" for e in late)
    # Nobody is promised a new program that cannot be paid for, as it would be a copy of its parent then.
    assert not any(c["what"] == "change in the player" for e in late for c in e["birth"]["coins"])
    assert all(len(e["player_parents"]) == 1 for e in late)
    assert all(e["teams"] != w.all[e["team_parents"][0]]["teams"] or len(e["team_parents"]) > 1 for e in late)  # fmt: skip


def talks(purse, prices, count=40):
    """So many conversations at the same time, each a reply for the next of these prices. None is a reply that never comes."""
    left, over = iter(prices), []

    def one(_):
        def say(_):
            time.sleep(0.01)
            price = next(left, prices[-1])
            if price is None:
                raise talk.NoReplyError("late")
            say.used = dict(dollars=price)  # ty: ignore[missing-attribute]

        with purse.pays(say) as ask:
            over.append(ask is None)
            if ask:
                try:
                    ask("")
                except talk.NoReplyError:
                    pass

    with ThreadPoolExecutor(6) as pool:
        [*pool.map(one, range(count))]
    return over.count(False)


@pytest.mark.parametrize("price, begun", [(0.02, 14), (0.099, 3), (0.5, 1)])
def test_conversations_stay_below_the_limit_and_use_it_up(price, begun):
    purse = author.Purse(0.30)
    assert talks(purse, [price]) == begun
    # Nobody can know the price of the first one before it is paid.
    assert purse.dollars == pytest.approx(begun * price) and (begun == 1 or purse.dollars <= 0.30)
    assert purse.spent and not purse.running
    # Without a limit all of them take place.
    assert talks(author.Purse(), [price]) == 40


def test_what_breaks_off_is_counted_and_gives_back_its_place():
    purse = author.Purse(1)
    assert talks(purse, [None], 5) == 5
    assert purse.dollars == pytest.approx(5 * author.HELD) and not purse.running
    with pytest.raises(ZeroDivisionError), purse.pays(lambda _: 1 / 0) as ask:
        ask("")
    assert purse.dollars == pytest.approx(6 * author.HELD) and not purse.running


def test_twins_are_looked_up_once_and_few_first_players_are_better_than_none(tmp_path, monkeypatch):  # fmt: skip
    count, looked = iter(range(2, 99)), []

    def model():
        def say(_):
            say.used = dict(dollars=0.02)  # ty: ignore[missing-attribute]
            return f"```js\nfunction act(s) {{ return s.turn % {next(count)} % s.actions.length; }}\nmodule.exports = {{act}};\n```"

        return say

    w = entities.World(tmp_path / "x", 2, 5, size=4, code=model, dollars=0.1)
    assert w.author
    some = w.author.first(8, "start", "")
    # The money was enough for these, and a run can begin with them.
    assert 1 < len(some) < 8 and w.author.purse.spent
    twins = [dict(id=k, tree=some[0], teams={}, player_parents=[]) for k in range(2)]
    main = threading.current_thread()
    monkeypatch.setattr(w.author, "past", lambda a, *_: looked.append((a["id"], threading.current_thread() is main)) or "")  # fmt: skip
    w.author.children([dict(players=(e, e), inside=True) for e in twins], 0, "", 1, twins, {}, {0: 0, 1: 0})  # fmt: skip
    # Both have a question, but what takes long was looked up for one of them.
    assert sum(is_main for _, is_main in looked) == 2 and sum(not x for _, x in looked) == 1


def test_whoever_reads_a_file_meanwhile_sees_all_of_it(tmp_path):
    file, big, done = tmp_path / "x.json", [*range(20000)], []
    dump(file, big)
    with ThreadPoolExecutor(2) as pool:
        for _ in range(2):
            pool.submit(lambda: [dump(file, big) for _ in range(60)] and done.append(1))
        while len(done) < 2:
            assert json.loads(file.read_text()) == big
    assert [f.name for f in tmp_path.iterdir()] == ["x.json"]


@needs_humans
def test_questions_tell_the_level_of_the_rules_that_are_played(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(author.blame, "Blame", lambda out, count, sets, most: seen.extend(sets))
    for rules, level in ((None, 50), ("gen3ou", 100)):
        seen.clear()
        w = entities.World(tmp_path / str(level), 1, 5, size=5, rules=rules, human=True, code=lambda: None)  # fmt: skip
        assert w.author
        assert f"of generation 3 at level {level}." in w.author.ask("", "", "")
        w.author.children([], 0, "", 1, [], {}, {})
        assert {m["level"] for m in seen} == {level}


def test_a_question_names_every_word_that_the_check_refuses(tmp_path):
    """Or a program is refused for a word that nobody warned of. Both pages are filled in from the check itself."""
    w = entities.run(tmp_path / "x", 1, 2, generations=0, size=2, cups=1)
    told = author.limits()
    words = re.findall(r"`(\w+)`", told["banned"])
    assert {"process", "global", "import", "Date", "await"} <= {*words} and told["steps"] == "10,000,000"  # fmt: skip
    for shows in ("moments", "battles"):
        text = author.Author(None, w.arena, shows=shows).ask("", "", "")
        assert told["banned"] in text and "at most 10,000,000 steps" in text
        # A fifth of the battles of a long run ended like this, and only one of its 220 programs knew of it.
        assert f"not over after {arena.TURNS} turns counts as half a win" in text
        assert not re.search(r"\{(games|turns|state|values|moves|mechanics|banned|steps|task|most|parents|answer)\}", text)  # fmt: skip
    code = "module.exports = {{act: s => ['{}'] && 0}}; // await\n"
    file = w.arena.out / "word.js"
    for word in ("harmless", *words):
        file.write_text(code.format(word))
        assert w.arena.fault(file) == (None if word == "harmless" else f"Banned word: {word}")


def test_only_an_edit_that_does_not_fit_goes_back_and_the_conversation_grows(tmp_path):
    """The model hears what is wrong as the next message. An edit that changes no choice is taken as it is: sent back, the next tries were no better, and the copy costs no battle."""  # fmt: skip
    code = "function act(s) {\n  const add = 0;\n  return s.actions.length > 99 ? add : 0;\n}\nmodule.exports = {act};\n"
    why = "SEEN: nothing\nCAUSE: A.\nIDEA: B.\nUNLESS: C.\nCHANGE: A change.\nEXPECT: Other choices.\n\n<<<<<<< SEARCH\n{}\n=======\n{}\n>>>>>>> REPLACE\n"
    replies = [("const added = 0;", "const added = 1;"), ("const add = 0;", "const add = 1;")]
    begun = []

    def model():
        heard = []
        begun.append(heard)

        def say(text):
            heard.append(text)
            return why.format(*replies[len(heard) - 1])

        return say

    w = entities.run(tmp_path / "x", 1, 2, generations=0, size=2, cups=1)
    a = author.Author(model, w.arena)
    got = a.write("1/child", "The question.", code, True, 20, None, (("A", [grow.CODE, code]),))
    (heard,) = begun
    assert heard[0] == "The question." and len(heard) == 2 and "0 times" in heard[1]
    assert got
    assert "add = 1" in got["tree"][1] and a.work["usable"] == 1
    said = (tmp_path / "x/generations/1/written/child-answer.md").read_text()
    assert heard[1] in said and not [*(tmp_path / "x").glob("try*")]


def test_players_that_are_code_are_written_mated_and_mended(tmp_path, monkeypatch):
    # In every generation, so that a short run has all kinds of children.
    monkeypatch.setattr(entities, "PACE", 1)
    """A stand-in for the language model: it is told what is wrong with an answer, and children come with their reasons."""
    heard = []
    good = "// {n}\nfunction act(s) {{ return s.turn % {n} ? 0 : s.actions.length - 1; }}\nmodule.exports = {{act}};"
    why = 'SEEN: "It wins about" and "no such words"\nCAUSE: A.\nIDEA: B.\nUNLESS: C.\nCHANGE: Another turn {n}.\nEXPECT: It switches\non other turns.\n\n'

    def model():
        def say(text):
            heard.append(text)
            n = 2 + len(heard) % 23
            if len(heard) == 1:
                return "```js\nmodule.exports = {act: () => surf};\n```"
            if "SEARCH" not in text:
                return ("" if "CHANGE" not in text else why.format(n=n)) + f"```js\n{good.format(n=n)}\n```"  # fmt: skip
            old = re.search(r"s\.turn % \d+", text)[0]  # ty: ignore[not-subscriptable]
            return why.format(n=n) + f"<<<<<<< SEARCH\n{old}\n=======\ns.turn % {n + 9}\n>>>>>>> REPLACE\n"  # fmt: skip

        return say

    out = tmp_path / "x"
    w = entities.run(out, 1, 2, generations=3, size=5, cups=2, code=model, shows="battles")
    assert all(e["tree"][0] == grow.CODE for e in w.all) and len(w.all) == 5 + 3 * 3
    assert any("cannot be used" in x and "surf" in x for x in heard)
    asked = [f.read_text() for f in out.glob("generations/*/written/*child*-asked.md")]
    assert any("Program B" in x for x in asked) and any("SEARCH" in x for x in asked)
    assert not any(re.search(r"\{(state|parents|task|answer|code|most)\}", x) for x in asked)

    # The record against each opponent is that of all matches of a program, whoever had it, and lost battles are told whole.
    def record(e):
        return w.record.met([x for x in w.all if w.same[x["id"]] == w.same[e["id"]]], w.same)

    rows = [json.loads(x) for f in out.glob("generations/[0-9]/matches.jsonl") for x in f.open()]
    for e in w.all[:5]:
        met, me = record(e), w.same[e["id"]]
        pairs = [(w.same[m["a"]], w.same[m["b"]]) for m in rows]
        assert sum(x["played"] for x in met.values()) == 4 * sum(me in p and p != (me, me) for p in pairs)  # fmt: skip
        for i, x in met.items():
            assert x["won"] + record(w.all[i])[me]["won"] == pytest.approx(x["played"])
            for f, who in x["lost"]:
                b = json.loads(f.read_text())
                assert w.same[who] == me and b["won"] != (1 if b["a"] == who else 0)
    # It need not guess whether a chance is a share or a percentage.
    assert all("`actions[k, move].accuracy` | number, 0" in x for x in asked)
    assert any(
        "A battle that it lost to #" in x and "<- you chose this" in x and "deals" in x
        for x in asked
    )
    # It may name no Pokémon and no move, so what it is told has no names.
    logs = [y for x in asked for y in re.findall(r"## A battle that it lost.*?(?=\n#|\Z)", x, re.S)]
    named = {n for f in out.glob("generations/*/battles/*") for t in json.loads(f.read_text())["turns"] for c in t["choices"] for n in [*c["names"], *(o.get("move") or o.get("switch") for o in c["options"])] if n}  # fmt: skip
    # The move Psychic has the name of a type.
    named -= {"Psychic"}
    assert logs and named
    assert not any(re.search(rf"\b{re.escape(n)}\b", x) for n in named for x in logs)
    # A child has little more room than its longer parent, or programs would only grow.
    a, b = w.all[0], w.all[1]
    assert w.author
    w.author.children(
        [dict(players=(a, b), inside=False)], 9, "room-", 1, w.all, w.ratings[0], w.same
    )
    assert "may have at most 13 lines" in heard[-1]
    # It knows how long both are now, or it can only guess whether its own is too long.
    sizes = [grow.size(x["tree"]) for x in (a, b)]
    assert re.findall(r"It has (\d+) lines", heard[-1]) == [*map(str, sizes)] and max(sizes) == 3
    long = "```js\n" + "// more\n" * 11 + good.format(n=2) + "\n```"
    with pytest.raises(ValueError, match="14 lines, and 13 are the most"):
        w.author.read(long, "9/long", None, False, 13)
    # The story has no whole programs, and says what came of each change. What the model did is counted.
    story = (out / "story.md").read_text()
    assert "module.exports" not in story and "## What came of the changes" in story
    assert not [*out.glob("try*")]
    rows = [json.loads(x) for x in (out / "progress.jsonl").open()]
    asks = [r["written_for_next"] for r in rows]
    assert all(x["usable"] <= x["asked"] and x["quotes_that_are_there"] * 2 == x["quotes"] for x in asks if x)  # fmt: skip
    assert sum(x.get("asked", 0) for x in asks) == len([*out.glob("generations/[s0-3]*/written/island0-*-asked.md")])  # fmt: skip
    # What came of a change is told to those who come later.
    assert any(re.search(r"^- .*Another turn.* \| \d+%.* \| \d+%$", x, re.M) for x in asked)
    changed = [e for e in w.all if e.get("mutation", {}).get("kind") == "written"]
    assert changed
    for e in changed:
        m = e["mutation"]
        assert (
            m["change"].startswith("Another turn") and m["expect"] == "It switches on other turns."
        )
        assert m["quotes"] == [1, 2]
        # What changed can be read by itself, and takes the first parent to the child.
        diff = (w.record.program(e).with_name("change.diff")).read_text().splitlines()
        new = [x[1:] for x in diff[2:] if x.startswith("+")]
        assert new and all(x in e["tree"][1].splitlines() for x in new)
        n = int(re.search(r"\d+", m["change"])[0])  # ty: ignore[not-subscriptable]
        # A patch changes only its place, and mating brings a whole program.
        assert f"s.turn % {n + 9}" in e["tree"][1] or good.format(n=n) in e["tree"][1]


def test_a_forecast_credits_single_moves_whoever_has_them():
    """Teams of six species that differ in one move only: those with a good move win, and so is expected of a set that nobody has had."""
    rng = np.random.default_rng(5)
    team = lambda k, move: {"emerald": [dict(species=f"s{j}", moves=[move if j == 0 else "x", f"m{k}"], item=f"i{(k + j) % 7}") for j in range(6)]}  # noqa: E731  # fmt: skip
    teams = {k: team(k, "good" if k % 2 else "bad") for k in range(20)}
    rows = [(0, a, 1, b, 4 if a % 2 > b % 2 else 0 if a % 2 < b % 2 else 2, 4) for a, b in (rng.permutation(20)[:2].tolist() for _ in range(60))]  # fmt: skip
    ahead = Forecast(rows, {0: [0], 1: [1]}, teams)
    good, bad = ahead.parties([team(99, "good"), team(99, "bad")])[0]
    assert good > bad + 0.5


def test_even_where_all_are_much_alike_the_different_are_chosen():
    good, near = np.array([1.0, 0.99, 0.98, 0.7]), np.full((4, 4), 0.95)
    near[3, :3] = near[:3, 3] = 0.8
    np.fill_diagonal(near, 1)
    assert 3 in birth.varied(good, near, 2)
    # One who is out of the choice stays out, however different it is.
    near[:3, 3] = near[3, :3] = 0.1
    assert {*birth.varied(np.array([1.0, 0.99, 0.98, -np.inf]), near, 3)} == {0, 1, 2}


def test_no_child_is_a_copy_of_the_living_and_the_dead_lend_pokemon(tmp_path):
    w = entities.World(tmp_path / "x", 1, 5, ("emerald",))
    u = w.games["emerald"]
    first = w.born(HIT, {"emerald": u.team(w.rng)}, 0)
    now = birth.SETTINGS | {"pair": 1.0, "change": 0.0}
    old = {"emerald": u.team(w.rng)}
    kids = [w.breeder.child(w.all, w.breeder.plan(w.all, (0, 0), (0, 0), 0, now, True), 1, [first]) for _ in range(10)]  # fmt: skip
    assert all(k["teams"] != first["teams"] for k in kids) and not w.breeder.alarms()
    came = [w.breeder.vary("emerald", first["teams"]["emerald"], [], "new Pokémon", old)[2]["now"] for _ in range(60)]  # fmt: skip
    assert 10 < sum(m in old["emerald"] for m in came) < 50


def test_two_teams_are_as_alike_from_either_side_whatever_they_know():
    rng = np.random.default_rng(3)
    # Some species learn fewer than four moves.
    some = [forecast.members({"emerald": [dict(species=f"s{(k + j) % 9}", moves=[f"m{x}" for x in rng.permutation(6)[: 1 + (k + j) % 4]], item=f"i{k % 3}") for j in range(6)]}) for k in range(12)]  # fmt: skip
    near = forecast.shared(some, some)
    assert np.allclose(near, near.T) and np.allclose(np.diag(near), forecast.SPREAD)
    # Or no guess could be drawn from it.
    assert np.linalg.eigvalsh(near).min() > -1e-9


def test_who_lives_on_past_the_latest_births_still_counts(tmp_path, monkeypatch):
    # With 192 teams a good one can live until 700 others are born after it.
    monkeypatch.setattr(entities, "RECENT", 1)
    monkeypatch.setattr(entities, "TRIAL", 2)
    monkeypatch.setattr(entities, "SPAR", 3)
    seen = []
    old = entities.Forecast.__init__
    monkeypatch.setattr(entities.Forecast, "__init__", lambda x, rows, *more: (seen.append({i for r in rows for i in r[:4]}), old(x, rows, *more))[1])  # fmt: skip
    say = lambda: lambda _: "SEEN: x\nCAUSE: a\nIDEA: b\nUNLESS: c\nCHANGE: y\nEXPECT: z\n```js\nmodule.exports = {act: s => s.turn % s.actions.length};\n```"  # noqa: E731  # fmt: skip
    w = entities.run(tmp_path / "x", 3, 2, generations=3, size=4, cups=4, code=say, human=True)
    assert len({*w.same.values()}) < len(w.same)
    for g in range(2):
        told = json.loads((w.out / f"generations/{g}/choice-island0.json").read_text())
        live = {e["id"] for e in told if not e.get("died")}
        # The second forecast of each generation is the one of teams.
        assert len(live) == 4 and live <= seen[2 * g + 1]


def test_a_run_can_begin_with_the_best_of_finished_runs(run, tmp_path):
    out, old = run
    other = tmp_path / "other"
    shutil.copytree(out, other)
    mark = lambda e: -round(sum(round(x[e["id"]], 2) for x in old.ratings), 2)  # noqa: E731
    # Other tests add entities to this run that never play.
    alive = sorted((e for e in old.all if e["died"] is None and e["fit"]), key=lambda e: (mark(e), e["id"]))  # fmt: skip
    w = entities.World(tmp_path / "x", 1, 5, size=5, founders=(out, other))
    w.settle(entities.Island(0, "main", dict(birth.SETTINGS), []), 0)
    # Three from the first and two from the second, the best of each with its own player and team.
    assert [e["how"] for e in w.all] == [f"#{alive[k // 2]['id']} of {[out, other][k % 2].name}" for k in range(5)]  # fmt: skip
    for k, e in enumerate(w.all):
        assert (e["tree"], e["teams"]) == (alive[k // 2]["tree"], alive[k // 2]["teams"])
    assert json.loads((w.out / "run.json").read_text())["founders"] == [str(out), str(other)]
    # An island that begins anew later on gets random ones.
    young = entities.Island(1, "young", dict(birth.SETTINGS), [])
    w.settle(young, 3)
    assert all(e["how"] == "random" for e in young.live)
    with pytest.raises(ValueError, match="rules"):
        entities.World(tmp_path / "y", 1, 5, size=5, rules="gen3ou", founders=(out,))


def test_an_earlier_change_is_told_in_a_line_with_what_came_of_it():
    """The ones that led to this program first, each without its reasons, or they would fill the question."""
    long = "It leaves when " + "the foe hits hard and " * 20
    everyone = [
        {"id": 0, "player_parents": []},
        {
            "id": 1,
            "player_parents": [0],
            "differs": {"0": 12.4},
            "mutation": {
                "change": "It heals sooner. This is because of turn 9.",
                "expect": "Fewer faints.",
            },
        },  # fmt: skip
        {
            "id": 2,
            "player_parents": [0],
            "differs": {"0": 3.0},
            "mutation": {"change": long, "expect": "More wins."},
        },  # fmt: skip
        {
            "id": 3,
            "player_parents": [0],
            "differs": {"0": 5.0},
            "mutation": {"change": "Not played yet.", "expect": ""},
        },  # fmt: skip
    ]
    it = author.Author.__new__(author.Author)
    it.lock, it.tries = threading.Lock(), []
    first, second = it.before(everyone, everyone[1], {0: 0.0, 1: 0.0, 2: math.log(3)}).split("\n")
    assert first == "- In the line of program A: It heals sooner. | 12% | 50%"
    said, other, share = second.split(" | ")
    assert (
        (other, share) == ("3%", "75%") and said.endswith(" ...") and len(said) <= author.GIST + 6
    )

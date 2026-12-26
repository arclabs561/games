import json

import numpy as np
import pytest

from pokemon.evolve import battles, coevolve, tune

SOURCE = tune.BASE.read_text()
RACE = (battles.HERE / "general/race.js").read_text()
needs = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").exists(), reason="needs the built simulator"
)


def teams(rng):
    return {g: coevolve.Teams(g, rng) for g in battles.GAMES}


def test_the_strongest_mix_is_even_and_copies_change_nothing():
    # Rock, paper, scissors and a player that loses to all three.
    rates = np.array(
        [[0.5, 0.1, 0.9, 0.9], [0.9, 0.5, 0.1, 0.9], [0.1, 0.9, 0.5, 0.9], [0.1, 0.1, 0.1, 0.5]]
    )
    p = coevolve.mix(rates)
    np.testing.assert_allclose(p[:3], 1 / 3, atol=0.03)
    assert p[3] < 0.01
    # Four more copies of rock share its weight, so scissors does not look stronger.
    which = [0, 0, 0, 0, 0, 1, 2, 3]
    many = rates[np.ix_(which, which)]
    q = coevolve.mix(many)
    assert abs(q[:5].sum() - p[0]) < 0.03
    np.testing.assert_allclose((many @ q)[4:], rates @ p, atol=0.03)
    # The plain average does change: paper gains 14 points from the copies.
    assert many.mean(1)[5] - rates.mean(1)[1] > 0.1


def test_ratings_recover_strength_from_noisy_contests():
    rng = np.random.default_rng(0)
    true = np.array([-1.0, 0.0, 1.0])
    pairs = np.array([rng.choice(3, 2, replace=False) for _ in range(3000)])
    scores = (rng.random(3000) < coevolve.chance(true[pairs[:, 0]] - true[pairs[:, 1]])).astype(
        float
    )
    players = [dict(how="start", parents=[])] * 3
    found, _ = coevolve.ratings(pairs, scores, coevolve.prior(players))
    np.testing.assert_allclose(found - found.mean(), true, atol=0.15)


def test_children_take_each_gene_from_a_parent_or_move_it():
    places = tune.genes(SOURCE)
    other = tune.build(SOURCE, places, np.full(len(places), 0.7))
    kid = coevolve.child(np.random.default_rng(1), SOURCE, other)
    assert coevolve.species(kid) == coevolve.species(SOURCE) == coevolve.species(other)

    def values(s):
        return np.array([float(s[a:b]) for a, b in tune.genes(s)])

    mum, dad, own = values(SOURCE), values(other), values(kid)
    same = np.isclose(own, mum, atol=1e-4) | np.isclose(own, dad, atol=1e-4)
    assert 0.4 < same.mean() < 0.95
    assert np.isclose(own, mum, atol=1e-4).any() and np.isclose(own, dad, atol=1e-4).any()


def test_a_changed_rule_makes_a_new_species():
    changed = SOURCE.replace("const kill = best", "const kill = !doll && best", 1)
    assert changed != SOURCE
    assert coevolve.species(changed) != coevolve.species(SOURCE)


def test_a_child_starts_from_its_parents_and_luck_does_not_own_the_mix(tmp_path):
    players = [dict(how="start", parents=[]) for _ in range(4)]
    players.append(dict(how="genes", parents=[0, 0]))
    pairs = np.array([[0, 1]] * 60 + [[2, 3]] * 2)
    scores = np.array([0.8] * 60 + [1.0] * 2)
    w, _ = coevolve.ratings(pairs, scores, coevolve.prior(players))
    assert abs(w[4] - w[0]) < 0.01 and w[0] - w[1] > 0.8
    # Two wins are weak evidence: player 2 must not become the only opponent.
    world = coevolve.World(tmp_path)
    world.players = players
    world.contests = [
        dict(kind="players", a=int(a), b=int(b), score=s)
        for (a, b), s in zip(pairs, scores, strict=True)
    ]
    _, p, error = coevolve.judge(np.random.default_rng(0), world)
    assert p[2] < 0.6 and p[0] + p[4] > 0.2
    assert error[2] > error[0] * 0.9


@needs
def test_a_good_player_can_return_and_a_broken_one_cannot(tmp_path):
    (tmp_path / "players").mkdir()
    world = coevolve.World(tmp_path)
    world.add("", old="plan", how="anchor", parents=[])
    places = tune.genes(RACE)
    for k in range(8):
        source = tune.build(RACE, places, np.full(len(places), 0.1 * k))
        # Players 1 to 4 are one family.
        family = dict(how="genes", parents=[1]) if k in (1, 2, 3) else dict(how="start", parents=[])
        world.add(source, born=0, **family)
    world.players[8]["broken"] = "looked at a hidden set"
    world.contests = [dict(kind="players", a=a, b=0) for a in range(1, 9)]
    world.workers = battles.Workers(tmp_path, 1)
    # Player 9 would be the best, but nobody has seen it play.
    world.add(RACE + "\n", how="genes", parents=[1], born=0)
    value = np.array([0.9, 0.6, 0.1, 0.55, 0.2, 0.5, 0.3, 0.45, 0.8, 0.99])
    rng = np.random.default_rng(0)
    alive = coevolve.breed_players(world, rng, value, 1, teams(rng))
    # The rule player and the broken one stay out. Player 1's own children 2 and 3 add only one more.
    assert alive[:5] == [1, 3, 5, 7, 6]
    assert all(a > 9 for a in alive[5:])
    assert len(alive) == coevolve.ALIVE
    # Every child is new, says how it was made, and acts unlike its parents somewhere.
    kids = [world.players[a] for a in alive[5:]]
    assert {"genes", "tree"} <= {k["how"] for k in kids} <= {"genes", "mix", "tree"}
    # What came from the other parent is listed first, then the one change to a rule.
    for k in kids:
        own = [d for d in k["did"] if d["edit"] != "mix"]
        assert len(own) == (k["how"] == "tree")
        assert not own or k["did"][-1] == own[0]
        assert (len(k["parents"]) == 2) == (len(k["did"]) > len(own))
    assert all(set(k["parents"]) <= {1, 2, 3, 4, 5, 6, 7} for k in kids)
    assert len({world.source(a) for a in alive}) == len(alive)


@needs
def test_children_that_crash_copy_or_change_too_much_are_dropped(tmp_path):
    (tmp_path / "players").mkdir()
    world = coevolve.World(tmp_path)
    world.workers = battles.Workers(tmp_path, 1)
    rng = np.random.default_rng(0)
    world.add(RACE, how="start", parents=[], born=0)
    states = coevolve.meet(world, rng, teams(rng), 0)
    # Take another action than the parent, in about one position of `every`.
    other = """
const whole = module.exports.act;
module.exports = { act: (s, notes) => {
  const move = whole(s, notes);
  return JSON.stringify(s).length % EVERY ? move : (move + 1) % s.actions.length;
} };"""
    sources = {
        "same": RACE + "\n// a remark",
        "crash": "module.exports = { act: s => s.nothing.here };",
        "a little": RACE + other.replace("EVERY", "10"),
        "a little again": RACE + "\n" + other.replace("EVERY", "10"),
        "nearly all": RACE + other.replace("EVERY", "1"),
    }
    children = [dict(name=n, source=x, parents=[0]) for n, x in sources.items()]
    assert [x["name"] for x in coevolve.novel(world, states, [0], children)] == ["a little"]


def test_longer_code_must_win_more():
    short = "function act(s) { return 0; } // free words here"
    long = short + "\nconst unused = [" + "1, " * 1000 + "];"
    assert coevolve.size(short) == 10
    assert coevolve.size(long) - coevolve.size(short) > 2000


@needs
def test_a_new_program_gets_tuned_children_before_it_can_be_dropped(tmp_path):
    (tmp_path / "players").mkdir()
    world = coevolve.World(tmp_path)
    world.workers = battles.Workers(tmp_path, 1)
    places = tune.genes(RACE)
    for k in range(6):
        source = tune.build(RACE, places, np.full(len(places), 0.1 * k))
        world.add(source, how="start", parents=[], born=0)
    weak = world.add(RACE.replace("0.95", "0.11"), how="model", parents=[0], born=1, written=1)  # fmt: skip
    world.contests = [dict(kind="players", a=a, b=0) for a in range(7)]
    value = np.array([0.6, 0.59, 0.58, 0.57, 0.56, 0.55, 0.1])
    rng = np.random.default_rng(0)
    alive = coevolve.breed_players(world, rng, value, 1, teams(rng))
    kids = [a for a in alive if world.players[a]["parents"] == [weak]]
    assert weak in alive and len(kids) == coevolve.NURSE // 2


class Fake:
    """Answers each request with a function, in place of real battles."""

    def __init__(self, answer):
        self.answer = answer

    def ask(self, requests, limit=0):
        return [self.answer(q) for q in requests]


def test_only_the_program_that_broke_a_rule_is_marked(tmp_path):
    def reply(q):
        names = [q["player"], q["against"]]
        for i, n in enumerate(names):
            if n.endswith("/1.js"):
                return dict(error="crashed", fault=i)
        if any(n.endswith("/2.js") for n in names):
            return dict(error="stopped")
        return dict(ok=[[1, 9, 0]] * len(q["games"]))

    world = coevolve.World(tmp_path)
    world.players = [{} for _ in range(4)]
    world.workers = Fake(reply)
    team = [0], [1], [1, 2, 3, 4]
    won = world.battle([(0, 1, "r", *team), (3, 2, "r", *team), (0, 3, "r", *team)])
    assert won == [None, None, 1]
    assert [i for i, p in enumerate(world.players) if "broken" in p] == [1, 2]

    # The computer was busy: each program is fine alone, so nobody is marked.
    world.players = [{} for _ in range(4)]
    world.workers = Fake(
        lambda q: dict(ok=[[1, 9, 0]]) if q["against"] == "plan" else dict(error="stopped")
    )
    assert world.battle([(0, 1, "r", *team)]) == [None]
    assert not any("broken" in p for p in world.players)

    # So busy that the trusted player cannot finish either.
    world.workers = Fake(lambda q: dict(error="stopped"))
    assert world.battle([(0, 1, "r", *team)]) == [None]
    assert not any("broken" in p for p in world.players)


@needs
def test_a_child_belongs_to_the_parent_it_is_closest_to(tmp_path, monkeypatch):
    (tmp_path / "players").mkdir()
    world = coevolve.World(tmp_path)
    other = "function act(s) { return s.forced ? 1 : 0; }\nmodule.exports = { act };\n"
    for source in (RACE, other):
        world.add(source, how="start", parents=[], born=0)
    # Crossing gives the father's program with one number changed. Then nothing else changes.
    near = other.replace("? 1", "? 2")
    monkeypatch.setattr(
        coevolve,
        "trees",
        lambda asks: [dict(child=near, did=[dict(edit="mix")]) if q["how"] == "mix" else {} for q in asks],
    )  # fmt: skip
    kids = coevolve.litter(world, np.random.default_rng(0), [0, 1], [0, 1], 20)
    assert {tuple(k["parents"]) for k in kids if len(set(k["parents"])) == 2} == {(1, 0)}
    assert all(k["did"] == [dict(edit="mix")] for k in kids)


def test_a_contest_swaps_the_teams_and_everyone_meets_the_same_opponents(tmp_path):
    class Pool:
        spec = dict(rules=dict(simulator="r"))

        def team(self, trio):
            return [int(x) for x in trio]

    class Trios:
        pool, now = Pool(), np.arange(coevolve.SIZE * 3).reshape(-1, 3)

        def draw(self, rng, k):
            return rng.integers(0, 99, (k, 3))

    # Whoever holds the team with the larger sum wins, so every paired contest is a draw.
    seen = []

    def reply(q):
        seen.extend((q["player"], q["against"], str(g["seed"])) for g in q["games"])
        return dict(ok=[[float(sum(g["team"]) > sum(g["rival"])), 9, 0] for g in q["games"]])

    world = coevolve.World(tmp_path)
    world.players = [dict(how="genes") for _ in range(5)]
    world.players[4]["broken"] = "crashed"
    world.workers = Fake(reply)
    weights = np.array([0, 0.5, 0.3, 0, 0.2])
    coevolve.player_contests(
        world, np.random.default_rng(0), {"g": Trios()}, [0, 3], weights, 0, 20
    )
    assert len(world.contests) == 40
    assert {c["score"] for c in world.contests} == {0.5}
    # Players 0 and 3 have no share in the mix and 4 is broken.
    assert {c["b"] for c in world.contests} == {1, 2}
    met = {
        a: [(c["b"], c["seed"], c["teams"]) for c in world.contests if c["a"] == a] for a in (0, 3)
    }
    assert met[0] == met[3]
    assert len(seen) == 80
    # A starting player stays an opponent for good, in about half of the contests.
    world.contests, world.players[2]["how"] = [], "start"
    weights = np.array([0, 1.0, 0, 0, 0])
    coevolve.player_contests(world, np.random.default_rng(0), {"g": Trios()}, [0], weights, 9, 200)
    assert 70 < sum(c["b"] == 2 for c in world.contests) < 130


def test_a_changed_rule_is_expected_to_cost_a_little():
    """Players that nobody has tried must not look as good as the parents they may have spoiled."""
    players = [
        dict(how="start", parents=[]),
        dict(how="tree", parents=[0]),
        dict(how="genes", parents=[1]),
        dict(how="tree", parents=[0, 2]),
    ]
    lean = coevolve.LEAN["tree"]
    assert lean < 0
    center = coevolve.expected(players)
    np.testing.assert_allclose(center, [0, lean, lean, 1.5 * lean])
    none = np.zeros((0, 2), int), np.zeros(0)
    np.testing.assert_allclose(
        coevolve.ratings(*none, coevolve.prior(players), center)[0], center, atol=1e-9
    )


def test_an_interrupted_generation_leaves_nothing_behind(tmp_path):
    for name in ("players", "inbox", "adopted"):
        (tmp_path / name).mkdir()
    world = coevolve.World(tmp_path)
    world.add("a", how="start", parents=[])
    world.keep([dict(kind="players", a=0, b=0, score=1)])
    (tmp_path / "log.jsonl").write_text('{"generation": 0}\n{"generation": 1}\n')
    before = [(tmp_path / f"{n}.jsonl").read_text() for n in ("players", "contests")]
    (tmp_path / "inbox/0-1.js").write_text("b")
    (tmp_path / "inbox/0-1.json").write_text('{"parents": [0], "idea": "x"}')

    # The interrupted attempt: nothing it did was saved, so the program must stay in the inbox.
    saved = list(world.players), list(world.contests)
    assert coevolve.adopt(world, 1) == [(1, "0-1")]
    world.keep([dict(kind="players", a=1, b=0, score=1)])
    assert (tmp_path / "inbox/0-1.js").exists()

    world.players, world.contests = saved
    world.trim(1)
    assert [(tmp_path / f"{n}.jsonl").read_text() for n in ("players", "contests")] == before
    assert json.loads((tmp_path / "log.jsonl").read_text()) == {"generation": 0}
    taken = coevolve.adopt(world, 1)
    assert taken == [(1, "0-1")]
    for _ in range(2):  # Doing it again does no harm.
        coevolve.file_away(tmp_path, taken)
    assert sorted(p.name for p in (tmp_path / "adopted").iterdir()) == ["1.js", "1.json"]


def test_genes_are_found_however_the_program_is_exported():
    body = "const x = s.a > 0.25 ? 1 : 0; return x; }"
    for source in (
        "function act(s) { " + body + "\nmodule.exports = {act};",
        "module.exports = { act(s) { " + body + " };",
        "module.exports = { act: s => { " + body + " };",
    ):
        assert [source[a:b] for a, b in tune.genes(source)] == ["0.25"], source


@needs
def test_a_short_run_stops_weak_players_early_and_can_continue(tmp_path, monkeypatch):
    monkeypatch.setattr(coevolve, "ROUNDS", ((24, 2), (3, 4)))
    monkeypatch.setattr(coevolve, "ALIVE", 6)
    # Team evolution is tested with its own study, and would take most of the time here.
    monkeypatch.setattr(
        coevolve,
        "evolve_teams",
        lambda world, rng, t, *_: t.log.append((t.now[:4], t.now[4:8], np.ones(4))),
    )
    start = tmp_path / "start.json"
    start.write_text(json.dumps({"race": str(battles.HERE / "general/race.js")}))
    out = tmp_path / "run"
    # A first attempt stopped before anything was saved.
    coevolve.begin(out, start, 126)
    coevolve.run(out, start, 1, 2)
    ids = [json.loads(x)["id"] for x in (out / "players.jsonl").read_text().splitlines()]
    assert ids == list(range(len(ids)))
    coevolve.run(out, start, 2, 2)
    log = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert [r["generation"] for r in log] == [0, 1]
    last = [c for x in (out / "contests.jsonl").open() for c in [json.loads(x)] if c["generation"]]
    count = {a: sum(c["a"] == a for c in last) for a in log[1]["alive"]}
    assert len(log[1]["rounds"][0]) == 3
    assert min(count[a] for a in log[1]["rounds"][0]) > max(
        n for a, n in count.items() if a not in log[1]["rounds"][0]
    )


def test_a_note_without_parents_or_an_idea_is_left_out():
    from pokemon.evolve.brief import missing

    assert missing({"parents": [0, 4], "idea": "Count poison."}, 5) is None
    assert missing(None, 5) == "no note"
    assert missing({"idea": "Count poison."}, 5) == "no parents"
    assert missing({"parents": [5], "idea": "Count poison."}, 5) == "a parent that does not exist"
    assert missing({"parents": ["4"], "idea": "Count poison."}, 5) == "a parent that does not exist"
    assert missing({"parents": [4]}, 5) == "no idea"


@needs
def test_first_difference_scoring_plays_shared_choices_once(tmp_path):
    texts = dict(
        parent="act: s => 0",
        same="act: s => s.turn < 0 ? 1 : 0",
        late="act: s => s.turn > 2 ? s.actions.length - 1 : 0",
        broken="act: s => { throw Error('no'); }",
    )
    files = {k: tmp_path / f"{k}.js" for k in texts}
    for k, f in files.items():
        f.write_text(f"module.exports = {{{texts[k]}}};")
    spec = battles.splits("emerald")
    games = battles.matchups(spec["train"], 2, "forks")
    ask = dict(rules=spec["rules"], turns=300, player=str(files["parent"]), against="plan")
    ask |= dict(
        games=games, samples=2, children=[str(files[k]) for k in ("same", "late", "broken")]
    )
    [got] = battles.Workers(tmp_path, 1).ask([dict(ask, job="forks")])
    out = got["ok"]
    assert out["errors"] == [None, None, "no"]
    for game in out["games"]:
        same, late, _ = game["forks"]
        assert same is None  # It never chose differently, so it scores exactly as its parent does.
        if late:  # The first two turns are shared.
            assert late["at"] >= 2
            assert len(late["child"]) == len(late["parent"]) == 2
    assert any(g["forks"][1] for g in out["games"])


@needs
def test_rebuilding_spares_the_winners_and_writes_down_every_new_set(tmp_path):
    rng = np.random.default_rng(0)
    t, world = coevolve.Teams("emerald", rng), coevolve.World(tmp_path)
    before, first = t.now.copy(), t.n
    coevolve.rebuild(world, rng, t, 3, 1.0)
    np.testing.assert_array_equal(t.now[:2], before[:2])
    assert ((t.now[2:] != before[2:]).sum(1) <= 1).all() and (t.now >= first).sum() > 20
    np.testing.assert_array_equal(t.pool.kin[t.now], t.pool.kin[before])
    rows = [json.loads(x) for x in (tmp_path / "builds.jsonl").open()]
    assert [r["set"] for r in rows] == t.pool.sets[first:]
    assert all(t.pool.names[r["parent"]] == r["set"]["species"] for r in rows)
    # Random teams stay the same yardstick.
    assert t.draw(rng, 500).max() < first

import numpy as np
import pytest

from pokemon.evolve import battles, coevolve, tune

needs = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").exists(), reason="needs the built simulator"
)


def test_longer_code_must_win_more():
    short = "function act(s) { return 0; } // free words here"
    long = short + "\nconst unused = [" + "1, " * 1000 + "];"
    assert coevolve.size(short) == 10
    assert coevolve.size(long) - coevolve.size(short) > 2000


class Fake:
    """Answers each request with a function, in place of real battles."""

    def __init__(self, answer):
        self.answer = answer

    def ask(self, requests, limit=0):
        return [self.answer(q) for q in requests]


def test_a_crash_costs_its_own_battle_and_not_the_others_asked_with_it(tmp_path):
    def reply(q):
        bad = any(g["seed"] == [3] for g in q["games"])
        return dict(error="crashed", fault=0) if bad else dict(ok=[[1, 9, 0]] * len(q["games"]))

    world = coevolve.World(tmp_path)
    world.players = [{}]
    world.workers = Fake(reply)
    assert world.battle([(0, 0, "r", [0], [1], [k]) for k in range(6)]) == [1, 1, 1, None, 1, 1]


def test_teams_do_not_evolve_on_battles_that_nobody_played(tmp_path):
    world = coevolve.World(tmp_path)
    world.players = [{}]
    world.workers = Fake(lambda q: dict(error="no simulator"))
    rng = np.random.default_rng(1)
    teams = coevolve.Teams("gold", rng)
    with pytest.raises(RuntimeError, match="no simulator"):
        coevolve.evolve_teams(world, rng, teams, np.ones(1))


def test_genes_are_found_however_the_program_is_exported():
    body = "const x = s.a > 0.25 ? 1 : 0; return x; }"
    for source in (
        "function act(s) { " + body + "\nmodule.exports = {act};",
        "module.exports = { act(s) { " + body + " };",
        "module.exports = { act: s => { " + body + " };",
    ):
        assert [source[a:b] for a, b in tune.genes(source)] == ["0.25"], source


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

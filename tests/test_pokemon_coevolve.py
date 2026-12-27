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

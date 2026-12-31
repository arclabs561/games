"""Matches against outside players: what fails must be seen, and may not bend the results of the rest."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pokemon.ou import rivals
from pokemon.ou.rivals import launch


@pytest.fixture
def play():
    pytest.importorskip("torch")
    from pokemon.ou.rivals import play

    return play


def test_every_rival_has_one_name_and_a_way_to_prepare_it():
    names = rivals.names()
    assert len(set(names)) == len(names) > 45
    assert {rivals.part(x) for x in names} == {"metamon", "foulplay", "birch", "engine"}
    assert rivals.part("GymLeader") == "metamon" and rivals.part("hand-wall") == "engine"
    assert rivals.saves("Kadabra4") == [("kadabra4", 50)]
    assert rivals.saves("KakunaEnsemble")[1] == ("kakuna", 28)


def test_a_battle_the_rival_cannot_finish_goes_with_its_pair(play, monkeypatch):
    asked = []

    def broken(todo, rows, code, env, workers):
        asked.append([tuple(q["job"]) for q in todo])
        with rows.open("a") as f:
            for q in todo:
                if tuple(q["job"]) == (0, 3):
                    raise RuntimeError("battle [0, 3]: The outside player stopped")
                # Whoever sits first in a pair wins, except that all of the broken pair would be ours.
                won = 1 if q["job"][1] // 2 == 1 else 1 - q["job"][1] % 2
                f.write(
                    json.dumps(
                        dict(job=q["job"], won=won, turns=9, refused=[0, 1], defaults=[0, 0])
                    )
                    + "\n"
                )

    monkeypatch.setattr(play.versus, "play", broken)
    monkeypatch.setenv("KAKUNA_HOME", "/nowhere")
    summary, rows = play.match("hand-even", "run/net.pt", ["a", "b", "c"], [0], 20, 1)
    assert summary["games"] == len(rows) == 38 and summary["stopped"] == 1
    assert summary["score"] == 0.5 and summary["net"] == "run/net.pt"
    # The second round asks only for what is missing.
    assert not set(asked[1]) & {(0, 0), (0, 1), (0, 2), (0, 3)} and len(asked[1]) == 36


def test_a_rival_that_does_not_start_says_why(play, tmp_path, monkeypatch):
    (tmp_path / "metamon-env/bin").mkdir(parents=True)
    (tmp_path / "metamon-env/bin/python").symlink_to(sys.executable)
    (tmp_path / "kakuna_server.py").write_text("raise SystemExit('no such memory')")
    monkeypatch.setenv("KAKUNA_HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="no such memory"), play.versus.hub(tmp_path):
        pass


def test_nothing_is_rented_beyond_what_was_allowed(tmp_path, monkeypatch):
    used = []
    monkeypatch.setattr(launch, "send", lambda *_: used.append("sent"))
    monkeypatch.setattr(launch, "hf", lambda *_: used.append("asked"))
    words = [str(tmp_path / "out"), "me/data", "t.json", "n.pt", "0", "100", "8"]
    monkeypatch.setattr(sys, "argv", ["launch", "--most", "0.1", *words, "Kakuna", "Abra"])
    with pytest.raises(SystemExit, match="More than"):
        launch.main()
    monkeypatch.setattr(sys, "argv", ["launch", "--most", "9", *words, "Kakuna,Nobody"])
    with pytest.raises(SystemExit, match="Nobody"):
        launch.main()
    # Every part of the blocks is another machine: one group at three hours is $0.09, two parts of it are $0.18.
    words[4] = "0/1"
    monkeypatch.setattr(sys, "argv", ["launch", "--most", "0.1", *words, "Kakuna"])
    with pytest.raises(SystemExit, match="More than"):
        launch.main()
    assert not used and not os.path.exists(words[0])


def test_results_are_read_from_logs_that_hold_other_things(tmp_path):
    row = dict(net="fresh2/net-00236.pt", rival="Abra", games=2, score=0.7, low=0.6, high=0.8)
    (tmp_path / "Abra.log").write_text(
        f'warning\n{{"against": "Abra", "won": 1}}\n{json.dumps(row)}\nfinished\n'
    )
    assert launch.results([str(tmp_path)]) == [["fresh2/net-00236.pt", "Abra", 0.7, 0.6, 0.8]]
    # Three times as many battles in another log count three times as much, and make the range narrower than either.
    more = row | dict(games=6, score=0.5, low=0.45, high=0.55)
    (tmp_path / "Abra-1.log").write_text(json.dumps(more))
    ((*_, score, low, high),) = launch.results([str(tmp_path)])
    assert score == 0.55 and 0.55 - low == pytest.approx((0.2**2 + 0.3**2) ** 0.5 / 8, abs=1e-4)
    assert high - 0.55 == pytest.approx(0.55 - low)


def test_the_safest_action_is_the_one_whose_worst_case_is_best():
    import ast

    # The server needs Foul Play's own environment, so only this function of it is taken.
    tree = ast.parse((Path(rivals.__file__).parent / "foulplay_server.py").read_text())
    tree.body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "safest"]
    space: dict = {}
    exec(compile(tree, "foulplay_server.py", "exec"), space)
    # The second row's best value is highest, but its worst is lowest. The third was given up by the search.
    assert space["safest"](3, 2, [3.0, 2.0, 9.0, -5.0, 8.0, None]) == 0
    assert space["safest"](2, 2, [1.0, 1.0, 2.0, 4.0]) == 1


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_a_rival_is_told_its_own_team_and_only_that(tmp_path):
    server = tmp_path / "server.py"
    server.write_text(
        "import json, sys\nsource, sink = open(sys.argv[2]), open(sys.argv[3], 'w')\n"
        "for x in source:\n    print(json.dumps({'choice': json.loads(x)['start']}), file=sink, flush=True)\n"
    )
    code = """
    const mon = name => ({set: {species: name, nature: "Bold", evs: {hp: 252}, moves: ["surf"]}});
    const battle = {gen: 3, turn: 1, log: []}, foe = {pokemon: [mon("Snorlax"), mon("Gengar")]};
    const side = {id: "p2", battle, foe, pokemon: [mon("Milotic")], activeRequest: {}};
    const act = require(process.argv[1]).player({seed: 5});
    console.log(JSON.stringify([act(side), act(side)]));
    """
    env = os.environ | dict(
        RIVAL_SERVER=str(server), RIVAL_PYTHON=sys.executable, KAKUNA_HOME="/nowhere"
    )
    script = str(Path(rivals.__file__).parents[2] / "outside_player.js")
    out = subprocess.run(
        ["node", "-e", code, script], env=env, capture_output=True, text=True, timeout=60
    )
    first, second = json.loads(out.stdout)
    milotic = dict(species="Milotic", nature="Bold", evs=dict(hp=252))
    assert first == dict(gen=3, me="p2", foes=2, seed=5, team=[milotic])
    # Only the first question of a battle tells it.
    assert second == "default"


def test_magpie_reads_a_battle_as_showdown_sends_it(tmp_path):
    # Stands in for Birch, which has no license and is not here: the parts of its program that the server replaces.
    home = tmp_path / "birch/arena"
    home.mkdir(parents=True)
    (home / "main.py").write_text("""
import json
class Game:
    def fail(self, where, error):
        send("default")
class Lines:
    pass
def send(text):
    raise SystemExit("the choice went to the wrong place")
def load(path):
    return path
def main(argv):
    lines, read = Lines(), []
    try:
        while True:
            read.append(lines.get(0.5))
            if read[-1].startswith("|inactive|Time left: 150 sec this turn"):
                if "|unknown" in read:
                    Game().fail("feed", ValueError("a new line"))
                send("/info {}")
                send(json.dumps([argv[-1], read[:-1]]))
                read = []
    except EOFError:
        return 0
""")
    ask = lambda seed, *lines: dict(  # noqa: E731
        start=seed and dict(seed=seed), lines=lines, request=dict(side="p1")
    )
    recoil = "|-damage|p1a: Gyarados|63/337|[from] Recoil"
    questions = [ask(7, "|start"), ask(None, recoil + "|[of] p2a: Salamence", "|turn|2"), ask(None)]
    questions += [ask(8, "|unknown"), ask(9, "|start"), ask(None, "|turn|2")]
    (tmp_path / "to").write_text("".join(json.dumps(q) + "\n" for q in questions))
    server = Path(rivals.__file__).parent / "birch_server.py"
    done = subprocess.run(
        [sys.executable, server, tmp_path, tmp_path / "to", tmp_path / "from", "cpu"],
        env=os.environ | dict(PYTHONPATH=str(tmp_path), BIRCH_ARGS="--threads 1"),
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    replies = [json.loads(x) for x in (tmp_path / "from").read_text().splitlines()]
    request = lambda n: "|request|" + json.dumps(dict(side="p1", rqid=n))  # noqa: E731
    heard = [json.loads(r["choice"]) for r in replies if "choice" in r]
    # The same number again after a refusal, so that it does not offer the refused choice once more.
    assert heard[:3] == [
        ["7", ["|start", request(1)]],
        ["7", [recoil, "|turn|2", request(2)]],
        ["7", ["|error|[Invalid choice]", request(2)]],
    ]
    # A battle it cannot follow is reported, not played blindly, and the next one starts afresh.
    assert "a new line" in replies[3]["error"] and len(replies) == 6
    assert heard[3:] == [["9", ["|start", request(1)]], ["9", ["|turn|2", request(2)]]]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_two_rivals_each_have_a_program_of_their_own(tmp_path):
    server = tmp_path / "server.py"
    server.write_text(
        "import json, os, sys\nsource, sink = open(sys.argv[2]), open(sys.argv[3], 'w')\n"
        "for x in source:\n    print(json.dumps({'choice': [os.environ['WHO'], json.loads(x)['lines']]}), file=sink, flush=True)\n"
    )
    code = """
    const battle = {gen: 3, turn: 1, log: ["|t:|1", "|turn|1"]}, one = {pokemon: [], battle, activeRequest: {}};
    const p1 = {...one, id: "p1", foe: one}, p2 = {...one, id: "p2", foe: one};
    const {open} = require(process.argv[1]), env = {...process.env, WHO: "first", RIVAL_TIMES: "1"};
    const first = open(env).player({seed: 1}), second = open({...process.env, WHO: "second"}).player({seed: 2});
    console.log(JSON.stringify([first(p1), second(p2)]));
    """
    env = os.environ | dict(
        RIVAL_SERVER=str(server), RIVAL_PYTHON=sys.executable, KAKUNA_HOME="/nowhere"
    )
    script = str(Path(rivals.__file__).parents[2] / "outside_player.js")
    out = subprocess.run(
        ["node", "-e", code, script], env=env, capture_output=True, text=True, timeout=60
    )
    # The settings of one, here whether it wants to hear the time, do not reach the other.
    assert json.loads(out.stdout) == [["first", ["|t:|1", "|turn|1"]], ["second", ["|turn|1"]]]


def test_a_rival_can_take_the_place_of_our_network(play, monkeypatch):
    seen = {}

    def note(todo, rows, code, env, workers):
        seen.update(env, code=code)
        with rows.open("a") as f:
            for q in todo:
                row = dict(job=q["job"], won=1, turns=9, refused=[0, 0], defaults=[0, 0])
                f.write(json.dumps(row) + "\n")

    monkeypatch.setattr(play.versus, "play", note)
    monkeypatch.setenv("KAKUNA_HOME", "/nowhere")
    summary, _ = play.match("hand-wall", "GymLeader", ["a", "b"], [0], 2, 1)
    first = json.loads(seen["FIRST"])
    assert (summary["net"], summary["rival"]) == ("GymLeader", "hand-wall")
    assert first["env"]["RULES_NAME"] == "GymLeader" and "STYLE" not in first["env"]
    assert seen["STYLE"] == "wall" and "RULES_NAME" not in seen
    play.match("hand-wall", "run/net.pt", ["a", "b"], [0], 2, 1)
    assert seen["OU_NET"] == "run/net.pt"

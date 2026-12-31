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
    assert {rivals.part(x) for x in names} == {"metamon", "foulplay", "engine"}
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
    assert not used and not os.path.exists(words[0])


def test_results_are_read_from_logs_that_hold_other_things(tmp_path):
    row = dict(net="fresh2/net-00236.pt", rival="Abra", games=2, score=0.7, low=0.6, high=0.8)
    (tmp_path / "Abra.log").write_text(
        f'warning\n{{"against": "Abra", "won": 1}}\n{json.dumps(row)}\nfinished\n'
    )
    assert launch.results([str(tmp_path)]) == [["fresh2/net-00236.pt", "Abra", 0.7, 0.6, 0.8]]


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

"""The trained network from outside that leads teams in sparring, with a small script in place of the network."""

import gc
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from pokemon.evolve import arena, author, battles, blame, coach, entities
from pokemon.evolve.coach import Coach

pytestmark = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir() or not shutil.which("sandbox-exec") or not arena.HUMANS.is_file(),
    reason="Requires frontier-setup, macOS and the human teams in ~/Data",
)  # fmt: skip

# It draws its choices from its own luck, first tries to send in who is in already, and writes down what it was asked.
SCRIPT = """
const fs = require("fs"), last = {};
fs.writeFileSync(__dirname + "/started", process.cwd());
function watcher(luck) {
  let n = 0;
  return side => ({seat: side.id, luck: luck + 7919 * n++, request: side.activeRequest});
}
function ask(all) {
  if (fs.existsSync(__dirname + "/deaf")) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0);
  fs.appendFileSync(__dirname + "/asked.jsonl", JSON.stringify(all.map(q => [q.battle, q.seat, q.over || false])) + "\\n");
  return all.map(q => {
    if (q.over) { delete last[q.battle + q.seat]; return {}; }
    const bench = q.request.side.pokemon.map((p, k) => [p, k + 1]).filter(([p]) => !p.active && !p.condition.endsWith(" fnt")).map(x => x[1]);
    const key = q.battle + q.seat;
    if (!last[key] && !q.request.forceSwitch) { last[key] = 1; return {choice: "switch 1"}; }
    if (q.request.forceSwitch) return {choice: "switch " + bench[q.luck % bench.length]};
    const moves = q.request.active[0].moves.map((m, k) => [m, k + 1]).filter(([m]) => !m.disabled).map(x => x[1]);
    return {choice: "move " + moves[q.luck % moves.length]};
  });
}
module.exports = {watcher, ask};
"""


@pytest.fixture
def stand_in(tmp_path):
    home = tmp_path / "ou"
    home.mkdir()
    (home / "player.js").write_text(SCRIPT)
    (home / "net.pt").write_bytes(b"any")
    return Coach(home / "net.pt", home)


def test_battles_in_step_end_like_the_same_ones_alone(stand_in):
    teams = arena.human_teams("training", rules="gen3ou")
    games = [dict(team=teams[k], rival=teams[k + 20], seed=[k, 2, 3, 4], luck=[k, 50 + k]) for k in range(12)]  # fmt: skip
    together, logs = stand_in.play("gen3ou", games, 300, keep=2)
    assert [stand_in.play("gen3ou", [g], 300)[0][0] for g in games] == together
    # Both sides win some, and a refused choice was asked again, so that the simulator never chose for anyone.
    assert {0, 1} <= {won for won, *_ in together} and not any(slips for _, _, slips, _ in together)
    assert len(logs) == 2 and all(any(x.startswith("|win|") for x in log) for log in logs)
    # The network hears of the end of every battle once, for both sides, and keeps nothing for it after that.
    asked = [q for line in (stand_in.home / "asked.jsonl").open() for q in json.loads(line)]
    over = Counter((b, seat) for b, seat, end in asked if end)
    # Alone, each of the 12 is battle 0.
    assert over == {(str(k), s): 1 + 12 * (k == 0) for k in range(12) for s in ("p1", "p2")}
    assert stand_in.play("gen3ou", games[:1], 3)[0][0][1] == 4


def test_a_program_takes_one_side_of_the_network_s_battles(stand_in, tmp_path):
    teams = arena.human_teams("training", rules="gen3ou")
    race = str(battles.HERE / "general/race.js")
    games = [dict(team=teams[k], rival=teams[k + 20], seed=[k, 2, 3, 4], luck=[k, 50 + k]) for k in range(8)]  # fmt: skip
    alone = stand_in.play("gen3ou", games, 300)[0]
    first = stand_in.play("gen3ou", [g | dict(players=[race, None]) for g in games], 300)[0]
    second = stand_in.play("gen3ou", [g | dict(players=[None, race]) for g in games], 300)[0]
    # The script chooses by lot, so a program that thinks beats it from either side, with teams that win some and lose some by lot.
    assert sum(won for won, *_ in first) >= 7 and sum(won for won, *_ in second) <= 1
    assert 1 <= sum(won for won, *_ in alone) <= 7 and not any(
        slips for _, _, slips, _ in first + second
    )
    # The network is asked only for its own side. The last 16 battles were half of each.
    asked = [q for line in (stand_in.home / "asked.jsonl").open() for q in json.loads(line)]
    assert Counter(seat for _, seat, end in asked if end) == {"p1": 16, "p2": 16}
    (tmp_path / "broken.js").write_text("module.exports = {act() { throw Error('no'); }};")
    won, _, slips, _ = stand_in.play("gen3ou", [games[0] | dict(players=[race, str(tmp_path / "broken.js")])], 300)[0][0]  # fmt: skip
    assert won == 1 and slips > 0


def test_a_network_that_never_answers_is_an_error(stand_in, monkeypatch):
    teams = arena.human_teams("training", rules="gen3ou")
    games = [dict(team=teams[0], rival=teams[1], seed=[1, 2, 3, 4], luck=[1, 2])]
    stand_in.play("gen3ou", games, 2)
    # It starts in the folder that has its own package, whatever is where the run started.
    assert Path((stand_in.home / "started").read_text()).samefile(stand_in.home.parent.parent)
    (stand_in.home / "deaf").touch()
    monkeypatch.setattr(coach, "PATIENCE", 1)
    with pytest.raises(RuntimeError, match="no answer in 1 seconds"):
        stand_in.play("gen3ou", games, 2)


def test_the_network_stops_with_whoever_has_it(stand_in, tmp_path):
    number = stand_in.process.pid
    del stand_in
    other = Coach(tmp_path / "ou/net.pt", tmp_path / "ou")
    mine = other.process.pid
    del other
    gc.collect()
    left = subprocess.run(["pgrep", "-P", str(os.getpid()), "-f", "crowd.js"], capture_output=True, text=True).stdout.split()  # fmt: skip
    assert str(mine) not in left and number != mine
    broken = Coach(tmp_path / "ou/net.pt", tmp_path / "ou")
    with pytest.raises(RuntimeError, match="The coach net-"):
        broken.play("gen3ou", [dict(team=[], rival=[], seed=[1, 2, 3, 4], luck=[1, 2])], 5)


def test_a_trained_network_leads_its_share_and_is_nobodys_parent(stand_in, tmp_path, monkeypatch):
    for k, v in dict(EARLY=2, SPAR=6, LED=2, TRIAL=5, LEADERS=2, FINALS=4).items():
        monkeypatch.setattr(entities, k, v)
    monkeypatch.setattr(arena, "LOOK", 32)
    # What a question shows is tested elsewhere, and takes most of the time.
    for k, v in dict(CLOSER=2, OF_EACH=1, MORE=2, LAST=1, AGAIN=2).items():
        monkeypatch.setattr(blame, k, v)
    monkeypatch.setattr(author, "LOOKED", 1)
    n = iter(range(2, 99))

    def model():
        return lambda _: f'SEEN: ""\nCAUSE: a\nIDEA: b\nUNLESS: c\nCHANGE: x\nEXPECT: y\n```js\nfunction act(s) {{ return s.turn % {next(n)} % s.actions.length; }}\nmodule.exports = {{act}};\n```'  # fmt: skip

    w = entities.run(tmp_path / "x", 3, 3, generations=3, size=4, cups=2, code=model, human=True, rules="gen3ou", trained=stand_in)  # fmt: skip
    for g in range(4):
        here = w.out / f"generations/{g}"
        some = json.loads((here / "sparring.json").read_text())
        led = {i: [row[1] for row in x if row[0] == arena.OUTSIDE] for i, x in some.items()}
        # Two of six battles of every team, against the same human teams for all.
        assert {len(x) for x in some.values()} == {6} and len({tuple(x) for x in led.values()}) == 1 == len({len(x) for x in led.values()}), led  # fmt: skip
        assert all(len(x) == 2 for x in led.values())
        logs = [*here.glob("battles/sparring-*-led-by-coach.json")]
        assert len(logs) == arena.LOGGED and json.loads(logs[0].read_text())["led"] == stand_in.name
    # It counts for teams, but it has no rating among players and no place among the parents.
    assert sum(r[0] == arena.OUTSIDE for r in w.rows) == 4 * 4 * 2
    assert arena.OUTSIDE not in w.ratings[0] and arena.OUTSIDE not in w.ratings[1]
    assert not any(i < 0 for e in w.all for i in e["player_parents"] + e["team_parents"])
    # Programs are written after the first two generations only.
    assert {e["born"] for e in w.all if e["parents"] and e["mutation"]["kind"] != "none"} == {1, 2}
    assert {e["born"] for e in w.all} == {0, 1, 2, 3}
    assert w.record.settings["trained"] == stand_in.name
    with pytest.raises(ValueError, match="human"):
        entities.World(tmp_path / "y", 1, 1, trained=stand_in)

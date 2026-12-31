"""The self-play player in Showdown battles: what it is told, and that it sees what the engine saw."""

import base64
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pokemon.ou import engine, reader, serve

PLAYER = Path(__file__).parents[1] / "pokemon/ou/player.js"
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="needs node")


def can_replay() -> bool:
    """Everything a comparison with the engine needs, none of which this repository holds."""
    try:
        engine.library()
        reader.binary()
    except FileNotFoundError:
        return False
    built = (engine.root() / "deps/pokemon-showdown/dist/sim").exists()
    return built and bool(shutil.which("node")) and importlib.util.find_spec("torch") is not None


ASKED = """
const {watcher} = require(process.argv[1]);
const sent = [];
const battle = {
  inputLog: [">player p1 " + JSON.stringify({name: "a", team: "MINE"}),
             ">player p2 " + JSON.stringify({name: "b", team: "THEIRS"})],
  log: ["|split|p2", "|switch|p2a: Mew|Mew|301/341", "|switch|p2a: Mew|Mew|89/100"],
  send: (type, data) => sent.push(type),
};
const side = {battle, id: "p1", name: "a", activeRequest: {side: "mine"}};
const look = watcher(7), out = [look(side)];
battle.send("sideupdate", "p2\\n|error|[Invalid choice] theirs");
battle.send("sideupdate", "p1\\n|-activate|p1a: Abra|move: Struggle");
battle.send("sideupdate", "p1\\n|request|{}");
battle.log.push("|turn|2");
out.push(look(side));
console.log(JSON.stringify({out, sent}));
"""


@needs_node
def test_the_player_is_told_only_what_its_side_was_sent():
    run = subprocess.run(["node", "-e", ASKED, str(PLAYER)], capture_output=True, check=True)
    got = json.loads(run.stdout)
    first, second = got["out"]
    request = '|request|{"side":"mine"}'
    assert first["start"] == {"name": "a", "team": "MINE", "seed": 7}
    assert first["writes"] == [["|switch|p2a: Mew|Mew|89/100", request]]
    assert second["start"] is None
    # Its own private line, then the new public lines with the request. Nothing of the other side's.
    assert second["writes"] == [["|-activate|p1a: Abra|move: Struggle"], ["|turn|2", request]]
    assert got["sent"] == ["sideupdate"] * 3  # the battle's own listener still hears everything


@needs_node
def test_a_missing_python_fails_instead_of_waiting():
    ask = 'require(process.argv[1]).seat({seed: 1})({id: "p1", battle: {log: [], inputLog: [">player p1 {}"]}})'
    env = os.environ | dict(OU_NET="net.pt", OU_PYTHON="/no/such/python")
    run = subprocess.run(
        ["node", "-e", ask, str(PLAYER)], env=env, capture_output=True, text=True, timeout=30
    )
    assert run.returncode and "/no/such/python" in run.stderr


@needs_node
def test_a_server_that_dies_at_once_is_reported_and_no_other_pokemon_package_is_used(tmp_path):
    (tmp_path / "pokemon").mkdir()
    (tmp_path / "pokemon/__init__.py").write_text("raise SystemExit('the wrong package')")
    ask = 'require(process.argv[1]).seat({seed: 1})({id: "p1", battle: {log: [], inputLog: [">player p1 {}"]}})'
    env = os.environ | dict(OU_NET="no-such-net.pt", OU_PYTHON=sys.executable)
    run = subprocess.run(
        ["node", "-e", ask, str(PLAYER)], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=30
    )  # fmt: skip
    assert run.returncode
    assert "The player stopped" in run.stderr
    assert "the wrong package" not in run.stderr


def test_an_action_without_a_command_is_never_chosen():
    mask = np.array([1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    legal = serve.legal_actions(mask, {0: "switch Mew", 1: "switch Abra", 6: "move cut"})
    assert legal.nonzero()[0].tolist() == [0, 6]
    with pytest.raises(RuntimeError):
        serve.legal_actions(mask, {})


@pytest.mark.skipif(not can_replay(), reason="needs torch, node and the built gen3ai checkout")
def test_showdown_shows_the_network_what_the_engine_showed_it(tmp_path, monkeypatch):
    from pokemon.ou import parity
    from pokemon.ou.net import Net, torch

    saved = tmp_path / "net.pt"
    weights = dict(width=32, heads=2, layers=2)
    torch.save(dict(settings=weights, average=Net(32, 2, 2).state_dict()), saved)
    monkeypatch.setenv("OU_PYTHON", sys.executable)
    os.environ.setdefault("OU_THREADS", "1")
    # A trapper that taunts, against two that know nothing but Splash: refused switches and
    # Struggle, the two things the battle tells one side and leaves out of its log.
    trap = "Dugtrio||Leftovers|ArenaTrap|taunt,splash||252,,,,,|M||||"
    idle = "Abra||Leftovers|Synchronize|splash|||M||||]Electrode||Leftovers|Static|splash|||M||||"
    pool = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:6]
    for teams, battles in (([trap, idle], 2), (pool, 6)):
        out = parity.compare(teams, battles, str(saved))
        assert not out["errors"]
        assert (out["same"], out["outcomes"]) == (out["decisions"], 0), out["differ"]
        assert out["decisions"] > 20
        if teams[0] == trap:
            assert out["refused"] > 0


def lines_of(battle: dict, seat: int) -> list[dict]:
    """What serve.py is asked in one side of a battle the engine recorded, with Showdown's help."""
    run = subprocess.run(
        ["node", "-e", ASKS, str(PLAYER), str(engine.root() / "deps/pokemon-showdown"), str(seat)],
        input=json.dumps(battle), capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(run.stdout)


ASKS = """
const {watcher} = require(process.argv[1]), {Battle} = require(process.argv[2] + "/dist/sim");
const record = JSON.parse(require("fs").readFileSync(0)), mine = "p" + (+process.argv[3] + 1);
const script = record.script.split("\\n").filter(Boolean), start = JSON.parse(script[0].slice(6));
const b = new Battle({formatid: start.formatid, seed: start.seed});
b.setPlayer("p1", start.p1); b.setPlayer("p2", start.p2);
const look = watcher(5), out = [];
let n = 0;
for (const command of script.slice(1)) {
  const m = /^CHOOSE (p[12]) (.*)/.exec(command);
  if (!m) continue;
  if (m[1] === mine) out.push({...look(b[mine]), force: record.seats[+process.argv[3]][n++].action, show: true});
  b.choose(m[1], m[2]);
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not can_replay(), reason="needs torch, node and the built engine")
def test_a_battle_is_played_the_same_alone_and_among_others(tmp_path):
    from pokemon.ou import parity
    from pokemon.ou.net import Net, torch

    saved = tmp_path / "net.pt"
    weights = dict(width=32, heads=2, layers=2)
    torch.save(dict(settings=weights, average=Net(32, 2, 2).state_dict()), saved)
    pool = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:6]
    battles = parity.record(pool, 4)
    asks = {(str(b), s): lines_of(r, s) for b, r in enumerate(battles) for s in (0, 1)}

    def play(names: list) -> dict:
        player, out = serve.Player(str(saved)), {k: [] for k in names}
        for turn in range(max(len(asks[k]) for k in names)):
            now = [k for k in names if turn < len(asks[k])]
            got = player.choose([asks[k][turn] | dict(battle=k[0]) for k in now])
            for k, reply in zip(now, got, strict=True):
                assert "error" not in reply, reply
                out[k].append(reply)
        assert len(player.seats) == len(names)
        player.close()
        return out

    together = play(list(asks))
    for key, replies in together.items():
        alone = play([key])[key]
        recorded = battles[int(key[0])]["seats"][key[1]]
        assert [r["row"] for r in replies] == [r["row"] for r in recorded]
        assert [r["choice"] for r in replies] == [r["choice"] for r in alone]
        assert np.allclose([r["win"] for r in replies], [r["win"] for r in alone], atol=2e-4)


@pytest.mark.skipif(not can_replay(), reason="needs torch, node and the built engine")
def test_another_choice_can_be_played_and_the_odds_of_all_are_told(tmp_path):
    from pokemon.ou import parity
    from pokemon.ou.net import Net, torch

    saved = tmp_path / "net.pt"
    weights = dict(width=32, heads=2, layers=2)
    torch.save(dict(settings=weights, average=Net(32, 2, 2).state_dict()), saved)
    pool = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:2]
    first = lines_of(parity.record(pool, 1)[0], 0)[0] | dict(battle="b", odds=True)
    player = serve.Player(str(saved))
    (free,) = player.choose([first])
    assert set(free["odds"]) >= {free["choice"]} and len(free["odds"]) > 1
    assert abs(sum(free["odds"].values()) - 1) < 1e-3 * len(free["odds"])
    other = next(c for c in free["odds"] if c != free["choice"])
    (forced,) = player.choose([first | dict(battle="c", force=other)])
    # What is played changes, and what the network thinks of the position does not.
    assert forced["choice"] == other and forced["odds"] == free["odds"]
    player.close()


@pytest.mark.skipif(not can_replay(), reason="needs torch, node and the built engine")
def test_a_side_that_fails_does_not_stop_the_others(tmp_path):
    from pokemon.ou import parity
    from pokemon.ou.net import Net, torch

    saved = tmp_path / "net.pt"
    weights = dict(width=32, heads=2, layers=2)
    torch.save(dict(settings=weights, average=Net(32, 2, 2).state_dict()), saved)
    pool = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:6]
    first = lines_of(parity.record(pool, 1)[0], 0)[0]
    player = serve.Player(str(saved))
    broken = first | dict(battle="broken", writes=[["|nonsense|x"]])
    good, bad = player.choose([first | dict(battle="good"), broken])
    assert "choice" in good and "error" in bad
    assert list(player.seats) == [("good", first["seat"])]
    player.choose([dict(battle="good", seat=first["seat"], over=True)])
    assert not player.seats and len(player.idle) == 1
    player.close()


@pytest.mark.skipif(not importlib.util.find_spec("torch"), reason="needs torch")
def test_a_pair_against_kakuna_exchanges_the_teams_and_nothing_else():
    from pokemon.ou import versus

    teams = [f"team {i}" for i in range(9)]
    rows = versus.requests(teams, 6, 0)
    mine = [q["teams"][q["seat"]] for q in rows]
    foes = [q["teams"][1 - q["seat"]] for q in rows]
    for a in range(0, 12, 2):
        assert (mine[a], foes[a]) == (foes[a + 1], mine[a + 1]) and mine[a] != foes[a]
        assert rows[a]["seed"] == rows[a + 1]["seed"] and rows[a]["seat"] == rows[a + 1]["seat"]
    assert sum(q["seat"] for q in rows) == 6
    again = versus.requests(teams, 6, 1)
    assert [q["seed"] for q in again] != [q["seed"] for q in rows]


@pytest.mark.skipif(not importlib.util.find_spec("torch"), reason="needs torch")
def test_the_table_shows_an_overconfident_player_as_one():
    from pokemon.ou import calibrate

    rng = np.random.default_rng(3)
    battle = np.repeat(np.arange(4000), 5)
    chance = np.repeat(rng.uniform(0.05, 0.95, 4000), 5)
    won = np.repeat(rng.random(4000), 5) < chance  # one result a battle
    honest = calibrate.table(battle, chance, won.astype(float))
    assert all(r["low"] - 0.02 < r["said"] < r["high"] + 0.02 for r in honest)
    boast = np.where(chance > 0.5, 0.97, 0.03)
    low, high = calibrate.table(battle, boast, won.astype(float))
    assert low["low"] > 0.1 and high["high"] < 0.9


@pytest.mark.skipif(not can_replay(), reason="needs torch, node and the built engine")
def test_a_rehearsal_teaches_the_copy_from_its_own_seat_only():
    from pokemon.ou import rehearse
    from pokemon.ou.net import Net, torch

    pool = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:6]
    s = rehearse.PRACTICE | dict(battles=8, threads=1, minibatch=64, steps=48)
    net, old = Net(32, 2, 2), Net(32, 2, 2).requires_grad_(False)
    before = [p.clone() for p in old.parameters()]
    e = engine.Engine(8, 1, pool)
    staged = []
    keep = e.stage

    def stage(i, teams, seeds, rival=0) -> None:
        staged.append((i, teams))
        keep(i, teams, seeds, rival)

    e.stage = stage
    asked = {net: 0, old: 0}
    for n in asked:
        n.register_forward_hook(lambda m, x, y: asked.__setitem__(m, asked[m] + len(x[0])))
    actor = rehearse.Rehearsal(e, net, old, 5, 5, s, "cpu", 1)
    data, _ = actor.collect()
    for i, who in staged:
        assert (who[np.arange(len(i)), i % 2] == 5).all()  # the learner always has its team
        assert (who[np.arange(len(i)), 1 - i % 2] < 5).all()
    battle, seat = data["seat"] // 2, data["seat"] % 2
    assert (seat == battle % 2).all() and set(battle) == set(range(8))
    assert 0 < asked[old] and len(data["act"]) <= asked[net] < asked[old] + len(data["act"]) + 99
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    rehearse.learn(net, Net(32, 2, 2), optimizer, data, s, "cpu", old)
    assert all(torch.equal(a, b) for a, b in zip(before, old.parameters(), strict=True))
    e.close()


@pytest.mark.skipif(not can_replay(), reason="needs torch, node and the built engine")
def test_a_reader_uses_none_of_the_computer_s_pipes_and_answers_long_lines():
    """macOS shares 16 MB among all pipes, so hundreds of readers with pipes starve other programs."""
    one = reader.Reader()
    try:
        for end in (one.process.stdin, one.process.stdout):
            assert end and stat.S_ISSOCK(os.fstat(end.fileno()).st_mode)
        one.send("FEED", json.dumps(["|" + "x" * 300_000]))  # more than the socket holds
        with pytest.raises(RuntimeError, match="the reader refused"):  # no battle is open
            one.receive()
    finally:
        one.close()
    assert one.process.returncode is not None


@pytest.mark.skipif(not can_replay(), reason="needs torch, node and the built engine")
def test_forgotten_and_silent_readers_are_stopped(tmp_path, monkeypatch):
    from pokemon.ou import parity
    from pokemon.ou.net import Net, torch

    lost = reader.Reader()
    process = lost.process
    del lost
    assert process.returncode is not None

    silent = reader.Reader()
    monkeypatch.setattr(reader, "PATIENCE", 0.2)
    with pytest.raises(TimeoutError):
        silent.receive()
    silent.close()
    monkeypatch.undo()

    saved = tmp_path / "net.pt"
    weights = dict(width=32, heads=2, layers=2)
    torch.save(dict(settings=weights, average=Net(32, 2, 2).state_dict()), saved)
    pool = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:6]
    first = lines_of(parity.record(pool, 1)[0], 0)[0]
    monkeypatch.setattr(serve, "KEPT", 2)
    player = serve.Player(str(saved))
    dropped = []
    for name in "abc":
        assert "choice" in player.choose([first | dict(battle=name)])[0]
        dropped.append(player.seats[name, first["seat"]].reader.process)
    assert [b for b, _ in player.seats] == ["b", "c"] and dropped[0].returncode is not None
    assert all("choice" in r for r in player.choose([first | dict(battle=n) for n in "xyz"]))
    assert [b for b, _ in player.seats] == ["x", "y", "z"]  # a batch is never cut short
    player.close()


@pytest.mark.skipif(not importlib.util.find_spec("torch"), reason="needs torch")
def test_only_a_gain_with_the_own_team_counts_as_practice():
    from pokemon.ou import rehearse

    rng = np.random.default_rng(4)
    stronger, easier = rng.normal(0, 0.1, (8, 1)), rng.normal(0, 0.1, (1, 8))
    scores = 0.5 + stronger + easier  # better copies and easier teams, but no practice effect
    assert np.allclose(rehearse.own_gains(scores), 0)
    assert np.allclose(rehearse.own_gains(scores + 0.04 * np.eye(8)), 0.04)


TEAMS = """
const { Teams } = require(process.argv[1] + "/dist/sim"), fs = require("fs");
const set = (moves, evs, more) => ({species: "Zapdos", name: "Zapdos", ability: "Pressure", nature: "Modest", item: "Leftovers",
  level: 100, gender: "N", moves: ["Thunderbolt", "Rest", "Sleep Talk", ...moves], evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0, ...evs}, ...more});
const cases = {
  untyped: set(["Hidden Power"], {spa: 252}), stamped: set(["Hidden Power"], {spa: 252}, {hpType: "Dark"}),
  attacker: set(["Hidden Power"], {atk: 252}), chosen: set(["Hidden Power Grass"], {spa: 252}, {ivs: {hp: 31, atk: 30, def: 31, spa: 30, spd: 31, spe: 31}}),
  none: set(["Drill Peck"], {spa: 252}),
};
if (process.argv[2] === "write") {
  fs.writeFileSync(process.argv[3], JSON.stringify(Object.fromEntries(Object.entries(cases).map(([k, s]) => [k, [Teams.pack([s])]]))));
} else {
  const read = JSON.parse(fs.readFileSync(process.argv[3]));
  console.log(JSON.stringify(Object.fromEntries(Object.entries(read).map(([k, [t]]) => [k, Teams.unpack(t)[0]]))));
}
"""


@pytest.mark.skipif(not can_replay(), reason="needs the engine, its reader, Showdown and torch")
def test_a_hidden_power_without_a_type_gets_one_people_use(tmp_path):
    showdown = str(engine.root() / "deps/pokemon-showdown")
    before, usage, after = (tmp_path / name for name in ("teams.json", "usage.json", "out.json"))
    subprocess.run(["node", "-e", TEAMS, showdown, "write", str(before)], check=True)
    # Grass is the special type in these statistics and Fighting the physical one; nobody uses Dark.
    moves = {"hiddenpowergrass": 0.5, "hiddenpowerfighting": 0.1, "thunderbolt": 0.9}
    usage.write_text(json.dumps({"pokemon": {"Zapdos": {"usage": 0.2, "moves": moves}}}))
    script = str(PLAYER.with_name("hidden.js"))
    subprocess.run(["node", script, showdown, str(before), str(usage), str(after)], check=True)
    # Smogon's own file has weights. 40 sets of Zapdos make the same shares.
    weights = dict(
        usage=0.2, Moves={k: 40 * v for k, v in moves.items()}, Abilities=dict(pressure=40)
    )
    usage.write_text(json.dumps({"info": {}, "data": {"Zapdos": weights}}))
    again = tmp_path / "again.json"
    subprocess.run(["node", script, showdown, str(before), str(usage), str(again)], check=True)
    assert again.read_text() == after.read_text()
    read = ["node", "-e", TEAMS, showdown, "read", str(after)]
    got = json.loads(subprocess.run(read, capture_output=True, check=True).stdout)

    def type_by_the_games_formula(ivs: dict) -> int:
        order = ("hp", "atk", "def", "spe", "spa", "spd")
        return sum((ivs[stat] & 1) << place for place, stat in enumerate(order)) * 15 // 63

    fighting, grass = 0, 10
    for name, kind in {"untyped": grass, "stamped": grass, "attacker": fighting}.items():
        assert type_by_the_games_formula(got[name]["ivs"]) == kind, name
    was, now = (json.loads(file.read_text()) for file in (before, after))
    assert was["chosen"] == now["chosen"]
    assert was["none"] == now["none"]


LOOKS = """
const {Battle} = require(process.argv[1] + "/dist/sim"), record = JSON.parse(require("fs").readFileSync(0));
const script = record.script.split("\\n").filter(Boolean), start = JSON.parse(script[0].slice(6));
const b = new Battle({formatid: start.formatid, seed: start.seed}), out = [[], []];
b.setPlayer("p1", start.p1); b.setPlayer("p2", start.p2);
function damage(me, foe, name, roll) {
  const move = b.dex.getActiveMove(name), [randomizer, dice, lines] = [b.randomizer, b.prng.clone(), b.log.length];
  move.willCrit = false; b.randomizer = x => Math.floor(x * roll / 100); b.setActiveMove(move, me, foe);
  const open = foe.runImmunity(move.type) && b.singleEvent("TryHit", foe.getAbility(), foe.abilityState, foe, me, move);
  const points = open === false || open === null ? 0 : b.actions.getDamage(me, foe, move, true);
  b.clearActiveMove(); b.randomizer = randomizer; b.prng = dice; b.log.length = lines;
  return points || 0;
}
function look(me, foe) {
  if (!me || !foe || me.fainted || foe.fainted) return null;
  const got = {turn: b.turn, names: [me.species.num, foe.species.num], speeds: [me.getActionSpeed(), foe.getActionSpeed()], moves: {}};
  for (const {id} of me.moveSlots) {
    const name = id === "hiddenpower" ? id + me.hpType.toLowerCase() : id;
    got.moves[name] = [85, 100].map(roll => damage(me, foe, name, roll));
  }
  return got;
}
for (const command of script.slice(1)) {
  const m = /^CHOOSE p([12]) (.*)/.exec(command);
  if (!m) continue;
  out[m[1] - 1].push(look(b.sides[m[1] - 1].active[0], b.sides[2 - m[1]].active[0]));
  b.choose("p" + m[1], m[2]);
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not can_replay(), reason="needs torch, node and the built gen3ai checkout")
def test_damage_and_speed_are_what_showdown_works_out():
    from pokemon.ou import parity
    from pokemon.ou.net import cut, torch
    from pokemon.ou.sums import SECRETS, stats, sums

    # Two hits in one move; others' power, or the damage itself, comes from things a row lacks.
    left_out = {"beatup", "endeavor", "counter", "mirrorcoat", "bide", "psywave", "present"}
    left_out |= {
        "lowkick",
        "magnitude",
        "spitup",
        "fissure",
        "horndrill",
        "sheercold",
        "guillotine",
    }
    data = json.loads((engine.root() / "data/pokemon/gen3_moves.json").read_text())
    number = {name: move["num"] for name, move in data.items()}
    twice = {"doublekick", "bonemerang"}
    pool = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:60]
    typed = {f"hiddenpower{name}": k for k, name in enumerate(SECRETS.split())}
    checked, wrong, met = 0, [], {"hidden power": 0, "other": 0}
    for battle in parity.record(pool, 5):
        run = subprocess.run(
            ["node", "-e", LOOKS, str(engine.root() / "deps/pokemon-showdown")],
            input=json.dumps(battle), capture_output=True, text=True, check=True,
        )  # fmt: skip
        looks = json.loads(run.stdout)
        rows = [
            np.stack([np.frombuffer(base64.b64decode(d["row"]), np.float32) for d in seat])
            for seat in battle["seats"]
        ]
        for seat, seen in enumerate(looks):
            for k, now in enumerate(seen):
                if now is None:
                    continue
                row = rows[seat][k].copy()
                ours, theirs = row[:732].reshape(6, 122), row[732:1464].reshape(6, 122)
                me, foe = (int(side[:, 121].argmax()) for side in (ours, theirs))
                assert [ours[me, 0], theirs[foe, 0]] == now["names"]
                # What the opponent knows of its own Pokemon: training, item and ability.
                told = [j for j, o in enumerate(looks[1 - seat]) if o and o["turn"] == now["turn"]]
                own = [rows[1 - seat][j][:732].reshape(6, 122) for j in told]
                own = [r[r[:, 0] == now["names"][1]] for r in own]
                if not own or not len(own[-1]):
                    continue
                for block in (slice(7, 10), slice(12, 16), slice(71, 89)):
                    theirs[foe, block] = own[-1][0, block]
                back = looks[1 - seat][told[-1]]["moves"]
                hidden = [typed[name] for name in back if name in typed]
                # The engine never tells the type. Here its guess is made certain and right.
                theirs[foe, 90:106] = np.isin(np.arange(16), hidden)
                x = torch.from_numpy(cut(row[None]))
                give, take, speed = (part[0].numpy() for part in sums(x))
                assert [speed[me], speed[6 + foe]] == now["speeds"]
                kept = x[0, 732 + 122 * foe :][:122].float()  # health as the network reads it
                left = max(1, round(float(stats(kept)[0] * kept[67])))
                slots = ours[me, 23:67].reshape(4, 11)[:, 0]
                for name, points in now["moves"].items():
                    if name in left_out or number[name] not in slots:
                        continue
                    got = give[me, list(slots).index(number[name])] * left
                    want = np.array(points) * (2 if name in twice else 1)
                    checked += 1
                    if abs(got - want).max() > 0.1:
                        wrong.append((name, got.round(1).tolist(), points, now["names"]))
                # What the opponent's strongest known move takes, if both chose once in this turn.
                once = [o["turn"] for o in seen if o].count(now["turn"]) == 1 == len(told)
                shown = set(theirs[foe, 23:67].reshape(4, 11)[:, 0]) - {0}
                known = {
                    n: p for n, p in back.items() if (237 if n in typed else number[n]) in shown
                }
                if not once or not known or left_out & set(known):
                    continue
                kept = x[0, 122 * me :][:122].float()
                left = max(1, round(float(stats(kept)[0] * kept[67])))
                want = np.max([np.array(p) * (2 if n in twice else 1) for n, p in known.items()], 0)
                strongest = max(known, key=lambda n: known[n][1])
                met["hidden power" if strongest in typed else "other"] += 1
                if abs(take[me] * left - want).max() > 0.1:
                    wrong.append(
                        (strongest, (take[me] * left).round(1).tolist(), want, now["names"])
                    )
    assert checked > 1000 and met["hidden power"] > 5 and met["other"] > 100, met
    assert not wrong, wrong[:20]

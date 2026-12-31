import json
import subprocess

import pytest

from pokemon.evolve import battles
from tests import pokemon_trios

pytestmark = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir(), reason="Requires frontier-setup"
)

SPY = """
const known = JSON.parse(NAMES);
const seen = [];
function act(s) {
  // Any text the player receives, wherever it is.
  const walk = x => { if (typeof x === "string") { if (known.includes(x.toLowerCase())) throw Error("Name leaked: " + x); }
    else if (x && typeof x === "object") for (const k in x) { if (known.includes(k.toLowerCase())) throw Error("Name leaked: " + k); walk(x[k]); } };
  walk(s);
  if (s.foes.length + s.unseen > 3) throw Error("Counted a hidden Pokemon twice");
  for (const row of [...s.give, ...s.take]) for (const x of row) if (!(x >= 0)) throw Error("Bad damage " + x);
  for (const a of s.actions) if (a.kind === "move" && !(a.accuracy >= 0 && a.accuracy <= 1 && a.knockout >= 0 && a.knockout <= 1.001)) throw Error("Bad action");
  for (const a of s.actions) if (a.kind === "move") {
    if (a.against.length !== s.foes.length || !a.against.every(x => x >= 0)) throw Error("Bad damage to the foes seen");
    if (!s.foes[s.foeActive].fainted && a.against[s.foeActive] !== a.damage) throw Error("Two numbers for the foe in front");
  }
  const best = s.actions.map(a => a.kind === "move" ? a.damage * a.accuracy : s.forced ? 1 : -1);
  return best.indexOf(Math.max(...best));
}
module.exports = {act};
"""


def names() -> list:
    code = (
        f"const {{lists}} = require({str(battles.HERE / 'names.js')!r}),"
        f"{{Dex}} = require({str(battles.DEPS / 'showdown/dist/sim')!r});"
        "console.log(JSON.stringify([...lists(Dex).keys()]))"
    )
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)  # fmt: skip


def test_a_general_player_sees_no_name_and_only_sound_numbers(tmp_path):
    # A condition that shares its word with a move.
    banned = [n for n in names() if n != "confusion"]
    assert "snorlax" in banned and "toxic" in banned
    spy = tmp_path / "spy.js"
    spy.write_text(SPY.replace("NAMES", json.dumps(json.dumps(banned))))
    workers = battles.Workers(tmp_path, 2)
    for game in battles.TWO_GAMES:
        teams = {game: pokemon_trios.splits(game)}
        found = pokemon_trios.score(
            workers, {"spy": str(spy)}, teams, "train", ("estimate",), 60, "rulebook-test"
        )["spy"]
        assert found["error"] is None
        assert found["slips"] == 0


def test_an_answer_that_is_not_an_action_ends_the_trial(tmp_path):
    bad = tmp_path / "bad.js"
    bad.write_text("module.exports = {act: s => 99};\n")
    found = pokemon_trios.score(
        battles.Workers(tmp_path, 1), {"bad": str(bad)}, {"emerald": pokemon_trios.splits("emerald")},
        "train", ("estimate",), 1, "rulebook-test",
    )["bad"]  # fmt: skip
    assert "not one of the actions" in found["error"]


def test_the_forced_rest_after_hyper_beam_has_sound_numbers():
    code = """
const {Battle} = require(SIM), {look} = require(RULES);
const mon = moves => [{species: "Slaking", ability: "Truant", moves, level: 100, evs: {hp: 0}, nature: "Hardy"}, {species: "Blissey", ability: "Natural Cure", moves: ["softboiled"], level: 100, nature: "Hardy"}];
for (let seed = 1; seed < 20; seed++) {
  const b = new Battle({formatid: "gen3customgame", seed: [seed, 2, 3, 4], p1: {name: "a", team: mon(["hyperbeam"])}, p2: {name: "b", team: mon(["bulkup"])}});
  if (b.p1.activeRequest.teamPreview) b.makeChoices("team 12", "team 12");
  b.makeChoices("move 1", "move 1");
  const {state, command} = look(b.p1);
  if (command[0][1] !== "recharge") continue;
  const a = state.actions[0];
  console.log(JSON.stringify([a.damage, a.knockout, a.works]));
  process.exit();
}
"""
    code = code.replace("SIM", json.dumps(str(battles.DEPS / "showdown/dist/sim")))
    code = code.replace("RULES", json.dumps(str(battles.HERE / "rulebook.js")))
    done = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True)
    assert json.loads(done.stdout) == [0, 0, False]


def in_battle(body: str) -> dict:
    code = f"""
const {{Battle}} = require({json.dumps(str(battles.DEPS / "showdown/dist/sim"))}), {{player}} = require({json.dumps(str(battles.HERE / "view.js"))});
// What a player is shown, and the command that each action stands for.
const seats = new WeakMap();
const look = side => {{
  if (!seats.has(side)) {{ const x = {{k: 0}}; x.ask = player(() => ({{act: s => {{ x.state = s; return x.k; }}}})); seats.set(side, x); }}
  const x = seats.get(side), command = [];
  x.k = 0; x.ask(side);
  for (x.k = 0; x.k < x.state.actions.length; x.k++) command.push(x.ask(side));
  return {{state: x.state, command}};
}};
const start = (gen, mine, foes) => {{
  const team = list => list.map(([species, moves, more]) => ({{species, moves, level: 50, nature: "Serious", evs: {{}}, ability: "Pressure", ...more}}));
  const b = new Battle({{formatid: `gen${{gen}}customgame`, seed: [1, 2, 3, 4], p1: {{name: "a", team: team(mine)}}, p2: {{name: "b", team: team(foes)}}}});
  if (b.p1.activeRequest.teamPreview) b.makeChoices("team 123", "team 123");
  return b;
}};
{body}
"""  # noqa: E501
    done = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def test_each_pokemon_keeps_its_place_when_others_switch():
    found = in_battle("""
const b = start(3, [["Snorlax", ["rest"]], ["Pikachu", ["agility"]]], [["Blissey", ["rest"]], ["Weezing", ["splash"]]]);
const seen = [];
const note = () => { const {state: s, command} = look(b.p1); seen.push([s.active, s.foeActive, s.foes.length, s.mine.map(x => x.stats.speed || 0), command.find(c => c.startsWith("switch"))]); };
note();
b.makeChoices("switch 2", "switch 2"); note();
b.makeChoices("move 1", "move 1"); note();
console.log(JSON.stringify(seen));
""")
    # The game's own slots swap, so the command is always "switch 2".
    assert found[0] == [0, 0, 1, [0, 0], "switch 2"]
    assert found[1] == [1, 1, 2, [0, 0], "switch 2"]
    assert found[2] == [1, 1, 2, [0, 2], "switch 2"]


@pytest.mark.parametrize("gen", [1, 2, 3, 4])
def test_damage_to_a_benched_foe_is_the_damage_done_when_it_is_in_front(gen):
    found = in_battle(f"""
const mine = [["Snorlax", ["splash", "bodyslam", "earthquake", "psychic", "surf", "seismictoss", "swordsdance"]]];
const b = start({gen}, mine, [["Gengar", ["splash"]], ["Zapdos", ["splash"]], ["Chansey", ["splash"]]]);
const seen = [], note = () => {{
  const s = look(b.p1).state, moves = s.actions.filter(a => a.kind === "move");
  seen.push({{front: s.foeActive, damage: moves.map(a => a.damage), against: moves.map(a => a.against)}});
}};
note();
// Turning to each of the others in turn changes nothing else, as Splash does nothing.
b.makeChoices("move 1", "switch 2"); note();
b.makeChoices("move 1", "switch 3"); note();
b.p2.pokemon.find(p => p.species.name === "Gengar").fainted = true; note();
console.log(JSON.stringify(seen));
""")
    first, second, third, last = found
    assert [x["front"] for x in found] == [0, 1, 2, 2]
    for k, row in enumerate(third["against"]):
        assert row == [first["damage"][k], second["damage"][k], third["damage"][k]]
        assert last["against"][k] == [0, *row[1:]]
    # Ground does not reach Zapdos, and nothing Normal reaches Gengar.
    assert (
        third["against"][2][1] == 0 and third["against"][1][0] == 0 and third["against"][2][2] > 0
    )


@pytest.mark.parametrize("gen", [1, 2, 3, 4])
def test_the_state_says_nothing_about_what_is_hidden(gen):
    found = in_battle(f"""
const mine = [["Snorlax", ["splash", "bodyslam", "surf"]], ["Pikachu", ["agility"]]];
const states = [["splash"], ["splash", "explosion", "toxic"]].map((moves, k) => {{
  const more = k ? {{item: "Leftovers", evs: {{hp: 252, def: 252, spd: 252, spe: 252}}}} : {{}};
  const b = start({gen}, mine, [["Gengar", moves, more], ["Zapdos", moves, more], [k ? "Chansey" : "Starmie", moves, more]]);
  look(b.p1);
  b.makeChoices("move 1", "switch 2");
  return look(b.p1).state;
}});
console.log(JSON.stringify(states));
""")
    assert found[0] == found[1]
    assert found[0]["actions"][1]["against"][0] == 0 < found[0]["actions"][2]["against"][0]


def test_moves_that_would_do_nothing_are_marked():
    found = in_battle("""
const out = {};
const works = b => Object.fromEntries(look(b.p1).state.actions.map((a, k) => [b.p1.activeRequest.active[0].moves[k]?.id, a.works]).filter(([x]) => x));
let b = start(3, [["Snorlax", ["rest", "roar", "refresh", "sleeptalk"]]], [["Blissey", ["splash"]]]);
out.fresh = works(b);
b = start(3, [["Snorlax", ["raindance", "spikes", "reflect", "wish"]]], [["Blissey", ["splash"]]]);
out.before = works(b);
b.makeChoices("move 1", "move 1"); out.rain = works(b).raindance;
b.makeChoices("move 3", "move 1"); out.reflect = works(b).reflect;
b.makeChoices("move 2", "move 1"); out.spikes1 = works(b).spikes;
b.makeChoices("move 2", "move 1"); b.makeChoices("move 2", "move 1"); out.spikes3 = works(b).spikes;
b.makeChoices("move 4", "move 1"); out.wish = works(b).wish;
b.makeChoices("move 1", "move 1"); out.later = works(b).wish;
console.log(JSON.stringify(out));
""")
    assert found["fresh"] == dict.fromkeys(["rest", "roar", "refresh", "sleeptalk"], False)
    assert found["before"] == dict.fromkeys(["raindance", "spikes", "reflect", "wish"], True)
    assert (found["rain"], found["reflect"], found["spikes1"]) == (False, False, True)
    assert (found["spikes3"], found["wish"], found["later"]) == (False, False, True)


def test_a_one_hit_knockout_and_a_decoy_say_who_would_faint():
    found = in_battle("""
const of = b => look(b.p1).state.actions.slice(0, 2).map(a => [a.damage, a.knockout, a.accuracy]);
const walrein = ["Walrein", ["sheercold", "surf"]], out = {};
out.open = of(start(3, [walrein], [["Swampert", ["splash"]]]));
out.sturdy = of(start(3, [walrein], [["Shuckle", ["splash"], {ability: "Sturdy"}]]));
out.higher = of(start(3, [walrein], [["Swampert", ["splash"], {level: 51}]]));
const b = start(3, [["Snorlax", ["selfdestruct", "splash"]]], [["Jolteon", ["substitute"]]]);
out.before = of(b)[0]; b.makeChoices("move 2", "move 1"); out.behind = of(b)[0];
b.makeChoices("move 1", "move 1"); out.survived = b.p2.active[0].hp > 0;
console.log(JSON.stringify(out));
""")
    assert found["open"][0] == [1, 1, 0.3]
    assert found["sturdy"][0][:2] == found["higher"][0][:2] == [0, 0]
    assert found["before"][:2] == [pytest.approx(found["behind"][0]), 1] and found["behind"][0] > 1
    # Behind a decoy nobody faints, as the simulator shows.
    assert found["behind"][1] == 0 and found["survived"]


# The move marked as the latest one, by place among the moves, and whether it is marked as having done nothing.
LAST = """
const last = b => { const moves = look(b.p1).state.actions.filter(a => a.kind === "move"), k = moves.findIndex(a => a.lastUsed);
  if (moves.some((a, j) => a.lastFailed && j !== k)) throw Error("Failed without being used");
  return k < 0 ? null : [k, moves[k].lastFailed]; };
"""


def test_the_latest_move_says_whether_it_did_anything():
    found = in_battle(
        LAST
        + """
const out = {};
let b = start(3, [["Snorlax", ["raindance", "swordsdance", "bodyslam", "thunder"]], ["Pikachu", ["agility"]]], [["Blissey", ["splash", "protect"]]]);
const after = (mine, theirs = "move 1") => { b.makeChoices(mine, theirs); return last(b); };
out.first = last(b);
out.rain = after("move 1"); out.again = after("move 1");
out.hit = after("move 3"); out.blocked = after("move 3", "move 2");
out.boost = after("move 2"); after("move 2"); after("move 2"); out.capped = after("move 2");
// Thunder with the worst accuracy, until it has missed once.
b.p1.active[0].boosts.accuracy = -6;
for (let k = 0; k < 8 && !out.missed; k++) { const at = b.log.length, seen = after("move 4"); if (b.log.slice(at).some(x => x.startsWith("|-miss|p1a"))) out.missed = seen; }
b.makeChoices("switch 2", "move 1"); out.newcomer = last(b);
b.makeChoices("switch 2", "move 1"); out.back = last(b);
after("move 1"); b.p1.active[0].setStatus("slp"); out.asleep = after("move 1");
console.log(JSON.stringify(out));
"""
    )
    assert found == {
        "first": None, "rain": [0, False], "again": [0, True], "boost": [1, False], "capped": [1, True],
        "hit": [2, False], "blocked": [2, True], "missed": [3, True], "newcomer": None, "back": None, "asleep": None,
    }  # fmt: skip


@pytest.mark.parametrize("gen", [1, 2])
def test_a_move_with_no_line_of_its_own_did_nothing_in_the_first_games(gen):
    found = in_battle(
        LAST
        + f"""
const b = start({gen}, [["Snorlax", ["teleport"]]], [["Blissey", ["splash"]]]);
// Poison takes its share right after our move there.
b.p1.active[0].setStatus("psn");
b.makeChoices("move 1", "move 1");
console.log(JSON.stringify(last(b)));
"""
    )
    assert found == [0, True]


def test_status_and_counter_follow_the_rules_in_use():
    found = in_battle("""
const move = (s, n) => s.actions.filter(a => a.kind === "move")[n], out = {};
// No tournament here limits sleep to one foe.
let b = start(3, [["Snorlax", ["spore", "counter"]]], [["Blissey", ["splash"]], ["Weezing", ["splash"]], ["Gengar", ["splash"]]]);
out.counter = move(look(b.p1).state, 1).works;
b.makeChoices("move 1", "move 1"); b.makeChoices("move 1", "switch 2");
b.p2.pokemon[0].cureStatus(); b.p2.pokemon[1].setStatus("slp");
out.sleep = move(look(b.p1).state, 0).works;
b.p2.active[0].cureStatus(); b.makeChoices("move 2", "switch 3");
out.ghost = move(look(b.p1).state, 1).works;
// Rest ends bad poison, and a new one starts from the beginning.
b = start(3, [["Snorlax", ["splash"]]], [["Blissey", ["toxic", "splash"]]]);
b.p1.active[0].setStatus("tox"); for (let k = 0; k < 3; k++) b.makeChoices("move 1", "move 2");
out.worn = look(b.p1).state.mine[0].wear;
b.p1.active[0].cureStatus(); b.p1.active[0].setStatus("tox"); b.makeChoices("move 1", "move 2");
out.again = look(b.p1).state.mine[0].wear;
b = start(4, [["Breloom", ["splash"], {ability: "Poison Heal"}]], [["Blissey", ["splash"]]]);
b.p1.active[0].setStatus("psn"); out.heals = look(b.p1).state.mine[0].wear;
console.log(JSON.stringify(out));
""")
    assert (found["counter"], found["sleep"], found["ghost"]) == (True, True, False)
    assert found["worn"] == 4 / 16 and found["again"] == 2 / 16, found
    assert found["heals"] == -1 / 8


def test_the_numbers_match_what_the_simulator_does():
    for gen in (1, 2, 3, 4):
        script = battles.HERE / "calibrate.js"
        done = subprocess.run(
            ["node", str(script), str(battles.DEPS / "showdown/dist/sim"), str(gen), "50"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        found = json.loads(done.stdout)
        assert 0.93 < found["damage"]["median"] < 1.05, (gen, found["damage"])
        wrong, total = found["order"]["plain"]
        assert wrong <= 0.03 * total, (gen, found["order"])
        assert found["knockouts"][0]["came"] < 0.03 and found["knockouts"][-1]["came"] > 0.9
        assert found["places"] == [0, 1, 2]

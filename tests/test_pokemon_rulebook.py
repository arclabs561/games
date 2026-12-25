import json
import subprocess

from pokemon.evolve import battles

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
    for game in battles.GAMES:
        teams = {game: battles.splits(game)}
        found = battles.score(
            workers, {"spy": str(spy)}, teams, "train", ("estimate",), 60, "rulebook-test"
        )["spy"]
        assert found["error"] is None
        assert found["slips"] == 0


def test_an_answer_that_is_not_an_action_ends_the_trial(tmp_path):
    bad = tmp_path / "bad.js"
    bad.write_text("module.exports = {act: s => 99};\n")
    found = battles.score(
        battles.Workers(tmp_path, 1), {"bad": str(bad)}, {"emerald": battles.splits("emerald")},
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

"""What a question says of the game, held to the simulator itself: every move, and every number in `mechanics.md`."""

import json
import re
import subprocess
from types import SimpleNamespace

import pytest

from pokemon.evolve import author, battles, fields

SIM = battles.DEPS / "showdown/dist/sim"
pytestmark = pytest.mark.skipif(not SIM.is_dir(), reason="Requires the simulator in ~/Data")
# What a status costs in many battles, and what one layer of hazards does.
MEASURE = """
const {Battle, Teams} = require(process.argv[1]), gen = +process.argv[2], out = {lost: [], par: [0, 0], thaw: [0, 0], self: [0, 0]};
const mon = (species, moves) => ({name: species, species, moves, item: "", ability: gen > 2 ? "No Ability" : "", nature: "Serious", evs: {hp: 252, def: 252}, ivs: {hp: 30, atk: 30, def: 30, spa: 30, spd: 30, spe: 30}, level: 100, gender: "M"});
const start = (a, b, n) => { const x = new Battle({formatid: `gen${gen}customgame`, seed: [n, n * 7 + 1, n * 13 + 2, n * 29 + 3], p1: {name: "a", team: Teams.pack(a)}, p2: {name: "b", team: Teams.pack(b)}}); if (x.requestState === "teampreview") x.makeChoices("team 1", "team 1"); return x; };
for (const s of ["slp", "par", "frz", "confusion", "brn", "psn", "tox"]) for (let n = 1; n <= 150; n++) {
  const b = start([mon("Tauros", ["splash"])], [mon("Blissey", ["splash"])], n), p = b.sides[0].active[0], fast = p.getStat("spe"); let lost = 0;
  if (s === "confusion") p.addVolatile(s); else p.setStatus(s, p, null, true);
  if (s === "par") out.slow = p.getStat("spe") / fast;
  for (let t = 0; t < 8; t++) {
    const at = b.log.length, hp = p.hp; b.makeChoices("move 1", "move 1"); const log = b.log.slice(at).join("\\n"), cant = /\\|cant\\|p1a/.test(log);
    if (s === "slp") { if (!cant) break; lost++; }
    if (s === "par") { out.par[0] += cant; out.par[1]++; }
    if (s === "frz") { out.thaw[0] += !p.status; out.thaw[1]++; if (!p.status) break; }
    if (s === "confusion") { if (!/-activate\\|p1a[^|]*\\|confusion/.test(log)) break; out.self[0] += !/\\|move\\|p1a/.test(log); out.self[1]++; }
    if (["brn", "psn", "tox"].includes(s)) { (out[s] ||= []).push((hp - p.hp) / p.maxhp); if (t === 2) { n = 999; break; } }
  }
  if (s === "slp") out.lost.push(lost);
}
out.hazard = [1, 2, 3].map(k => { const b = start([mon("Tauros", ["splash"]), mon("Miltank", ["splash"])], [mon("Forretress", ["spikes", "splash"])], 5); for (let i = 0; i < k; i++) b.makeChoices("move 1", "move 1"); b.makeChoices("switch 2", "move 2"); const p = b.sides[0].active[0]; return (p.maxhp - p.hp) / p.maxhp; });
console.log(JSON.stringify(out));
"""


@pytest.mark.parametrize("gen, longest, thaws, layers", [(2, 6, 0.1, [1 / 8] * 3), (3, 4, 0.2, [1 / 8, 1 / 6, 1 / 4])])  # fmt: skip
def test_the_game_works_as_the_question_says(gen, longest, thaws, layers):
    done = subprocess.run(["node", "-e", MEASURE, str(SIM), str(gen)], capture_output=True, text=True, check=True)  # fmt: skip
    got = json.loads(done.stdout)
    assert min(got["lost"]) == 1 and max(got["lost"]) == longest
    share = lambda x: x[0] / x[1]  # noqa: E731
    assert share(got["par"]) == pytest.approx(1 / 4, abs=0.05) and got["slow"] == pytest.approx(1 / 4, abs=0.02)  # fmt: skip
    assert share(got["thaw"]) == pytest.approx(thaws, abs=0.04)
    assert share(got["self"]) == pytest.approx(1 / 2, abs=0.08)
    assert got["brn"] == pytest.approx([1 / 8] * 3, abs=0.01) == got["psn"]
    assert got["tox"] == pytest.approx([1 / 16, 2 / 16, 3 / 16], abs=0.01)
    assert got["hazard"] == pytest.approx(layers, abs=0.01)
    text = author.mechanics([SimpleNamespace(gen=gen)])
    assert f"one to {['four', 'six'][gen == 2]} turns" in text and f"one turn of {['five', 'ten'][gen == 2]}" in text  # fmt: skip
    assert "[2]" not in text and "[3]" not in text
    both = author.mechanics([SimpleNamespace(gen=2), SimpleNamespace(gen=3)])
    assert "In generation 2: " in both and "In generation 3: " in both


@pytest.mark.parametrize("gen", [2, 3])
def test_no_move_is_left_without_a_word_on_what_it_does(tmp_path, gen):
    """Every move of the game is asked for in a battle. One that nothing is said of would look like one that does nothing."""
    names = "const {Dex} = require(process.argv[1]), g = +process.argv[2]; console.log(JSON.stringify(Dex.forGen(g).moves.all().filter(m => m.gen <= g && !m.isNonstandard && m.id !== 'struggle').map(m => [m.name, m.category])))"  # fmt: skip
    every = json.loads(subprocess.run(["node", "-e", names, str(SIM), str(gen)], capture_output=True, text=True, check=True).stdout)  # fmt: skip
    one = dict(name="Tauros", species="Tauros", item="", ability="Intimidate" if gen > 2 else "", nature="Serious", evs=dict.fromkeys(battles_stats(), 0), ivs=dict.fromkeys(battles_stats(), 30), gender="M", level=100, shiny=False)  # fmt: skip
    sets = [one | dict(moves=[name]) for name, _ in every]
    table = fields.moves(battles.Workers(tmp_path, 3), tmp_path, SimpleNamespace(gen=gen), sets)
    assert len(every) > 240 and not [*tmp_path.iterdir()] and "unknown" not in table
    # Whatever does no damage has at least one effect after its type and uses.
    bare = [x for x in table.split("\n") if re.search(r"no damage(, accuracy [\d.]+)?, uses \d+(, priority -?\d+)?$", x)]  # fmt: skip
    assert not bare
    told = {*re.findall(r"special (\w+)", table)} - {"power"}
    page = (battles.HERE / "state.md").read_text()
    assert told and all(f'"{x}": ' in page for x in told)
    assert not [n for n, _ in every if n != "Psychic" and re.search(rf"\b{re.escape(n)}\b", table)]


def battles_stats():
    return ("hp", "atk", "def", "spa", "spd", "spe")

"""Generated players must see only public facts, and must not hang or reach the machine."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from pokemon import practice
from pokemon.evolve import battles

DEPS = Path(os.environ.get("POKEMON_DEPS", practice.DEFAULT_DEPS))
pytestmark = pytest.mark.skipif(
    not (DEPS / "showdown/dist/sim").is_dir() or not shutil.which("sandbox-exec"),
    reason="Requires frontier-setup and macOS",
)
MON = dict(
    ability="Pressure",
    nature="Serious",
    level=50,
    item="",
    gender="N",
    ivs=dict.fromkeys(("hp", "atk", "def", "spa", "spd", "spe"), 31),
    evs=dict.fromkeys(("hp", "atk", "def", "spa", "spd", "spe"), 0),
)
TEAM = [dict(MON, species=s, moves=["Tackle", "Rest"]) for s in ("Mewtwo", "Suicune", "Entei")]
START = "module.exports = {choose(side) { const foe = side.foe.active[0], me = side.active[0]; "


def run(tmp_path, body, limit=30.0):
    program = tmp_path / "player.js"
    program.write_text(
        START
        + body
        + ' const ask = side.activeRequest; if (ask.forceSwitch) return "switch " + (side.pokemon.findIndex(p => !p.fainted && !p.isActive) + 1);'
        + ' return "move " + (ask.active[0].moves.findIndex(m => !m.disabled) + 1); }};'
    )
    games = [dict(team=TEAM, rival=TEAM, seed=[1, 2, 3, 4])]
    return battles.Workers(tmp_path, 1).ask(
        [
            dict(
                job="match",
                rules="gen3",
                turns=300,
                player=str(program),
                against="plan",
                games=games,
            )
        ],
        limit,
    )[0]


def test_a_fair_player_finishes(tmp_path):
    r = run(
        tmp_path,
        "if (foe.hp > 48 || foe.maxhp !== 48) throw Error('exact HP'); if (side.foe.pokemon.length > side.foe.pokemonLeft + 2) throw Error('bench');",
    )
    assert "ok" in r, r


@pytest.mark.parametrize(
    "body",
    [
        "foe.set;",
        "foe.item;",
        "foe.moveSlots;",
        "foe.ability;",
        "foe.getStat('atk');",
        "me.side.foe.active[0].set;",
        "side.foe.activeRequest;",
        "side.battle.sides;",
        "side.battle.prng;",
        "me.battle;",
        "me.statusState;",
        "me.hp = 999;",
        "side.foe.active[0].hp = 0;",
        "Object.keys(foe);",
        "try { foe.item; } catch (e) {}",
        "require('fs');",
        "process.exit();",
        "me.getStat['const' + 'ructor']('return process')();",
        "Math.random();",
    ],
)
def test_a_cheat_is_refused(tmp_path, body):
    r = run(tmp_path, body)
    assert "error" in r and r.get("fault") == 0 or "Banned" in r.get("error", ""), r


def test_a_program_that_insists_on_an_illegal_command_is_at_fault(tmp_path):
    r = run(tmp_path, "return 'move 9';")
    assert "Illegal command move 9" in r["error"] and r["fault"] == 0


def test_a_program_that_fails_while_loading_is_at_fault_on_either_side(tmp_path):
    bad = tmp_path / "bad.js"
    bad.write_text("module.exports = {choose: nothing.here};")
    ask = dict(job="match", rules="gen3", turns=300)
    ask["games"] = [dict(team=TEAM, rival=TEAM, seed=[1, 2, 3, 4])]
    found = battles.Workers(tmp_path, 1).ask(
        [dict(ask, player=str(bad), against="plan"), dict(ask, player="plan", against=str(bad))]
    )
    assert [r["fault"] for r in found] == [0, 1]


def test_quoted_slashes_cannot_hide_code(tmp_path):
    r = run(tmp_path, "const a = 'http://x'; require('fs');")
    assert "Banned" in r["error"]
    assert "ok" in run(tmp_path, "const a = 'http://x'; /* require('fs') */ // process\n")


def test_the_log_hides_exact_hp(tmp_path):
    r = run(
        tmp_path,
        "if (side.battle.log.some(x => x.startsWith('|debug|') || /^\\|(switch|-damage|-heal)\\|p2a/.test(x) && !/\\/(48|100)\\b|fnt/.test(x))) throw Error('exact HP');",
    )
    assert "ok" in r, r


def test_lessons_hide_exact_hp_too(tmp_path):
    program = tmp_path / "p.js"
    program.write_text("exports.read = side => side.battle.log;")
    battles.lesson_code(program, tmp_path / "code")
    log = ["|move|a", "|split|p1", "|-damage|p1a: A|123/300", "|-damage|p1a: A|41/100", "|turn|2"]
    script = f"console.log(JSON.stringify(require('{tmp_path}/code/plan_player.js').read({{battle: {{log: {json.dumps(log)}}}}})))"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [log[0], log[3], log[4]]


def test_only_seen_opponents_are_listed(tmp_path):
    r = run(
        tmp_path,
        "if (side.battle.turn === 1 && side.foe.pokemon.length !== 1) throw Error('saw the bench');",
    )
    assert "ok" in r, r


def test_a_player_that_never_answers_is_stopped(tmp_path):
    assert "Too much work" in run(tmp_path, "while (true) {}")["error"]
    # One slow call inside JavaScript itself escapes the count, so the clock ends it.
    slow = "/^(a+)+$/.test('a'.repeat(60) + 'b');"
    assert "ran out of time" in run(tmp_path, slow, 5)["error"]


def test_the_sandbox_blocks_files_and_network():
    w = battles.Workers(DEPS, 1)
    node = w.command[: w.command.index("--disallow-code-generation-from-strings")]
    import subprocess

    probe = (
        "const fs=require('fs');const t=f=>{try{f();return 1}catch{return 0}};"
        "const home=process.env.HOME;const s=require('net').connect(443,'1.1.1.1');"
        "const f=n=>{console.log(JSON.stringify([t(()=>fs.readFileSync(home+'/.zshrc')),t(()=>fs.writeFileSync('/tmp/p121-probe','x')),t(()=>require('child_process').execSync('true')),n]));process.exit()};"
        "s.on('connect',()=>f(1));s.on('error',()=>f(0));"
    )
    out = subprocess.run([*node, "-e", probe], capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "[0,0,0,0]", out


@pytest.mark.parametrize(
    "code",
    [
        "Object.getPrototypeOf([]).push = () => {}; module.exports = {act: () => 0};",
        "Object.getPrototypeOf([][Symbol.iterator]()).next = () => 0; module.exports = {act: () => 0};",
        "JSON = {}; module.exports = {act: () => 0};",
        "const g = (function () { return this; })(); g['pro' + 'cess'].pid; module.exports = {act: () => 0};",
        "module.exports = {act: () => { for (;;); }};",
        "module.exports = {act: () => { for (;;) try { for (;;); } catch (e) {} }};",
        "const f = n => n ? f(n - 1) + f(n - 1) : 0; module.exports = {act: () => f(60)};",
        "module.exports = {act: () => { const $step = () => {}; for (;;); }};",
    ],
)
def test_a_program_can_neither_change_the_language_nor_run_for_ever(tmp_path, code):
    program = tmp_path / "player.js"
    program.write_text(code)
    games = [dict(team=TEAM, rival=TEAM, seed=[1, 2, 3, 4])]
    ask = dict(job="match", rules="gen3", turns=300, player=str(program), against="plan", games=games)  # fmt: skip
    (r,) = battles.Workers(tmp_path, 1).ask([ask], 60)
    # Stopped by a rule, not by the clock.
    assert "error" in r and r["error"] != "Worker stopped or ran out of time", r


def test_the_count_changes_nothing_a_program_does(tmp_path):
    program = tmp_path / "player.js"
    program.write_text("""
const twice = x => ({y: 2 * x}), sum = (...a) => { let t = 0; for (const x of a) t += x; return t; };
class A { get v() { return 5; } add(x) { return this.v + x; } }
function act() {
  let k = 0; do k++; while (k < 3); while (k < 6) k++;
  for (const x in {a: 1, b: 2}) if (x) k += 1; else k -= 1;
  outer: for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { if (j === 1) continue outer; k += [1, 2].map(x => x * 2).reduce((a, b) => a + b); }
  return k + twice(3).y + sum(1, 2, 3) + new A().add(1);
}
module.exports = {act};
""")
    code = f"const a = require({json.dumps(str(battles.HERE / 'view.js'))}).load({json.dumps(str(program))})().act; console.log(a())"
    sim = str(DEPS / "showdown/dist/sim")
    done = subprocess.run(["node", "-e", code, "x", sim], capture_output=True, text=True, check=True)  # fmt: skip
    # 6 + 2 + 3 * 6, then 6, 6 and 6.
    assert int(done.stdout) == 44

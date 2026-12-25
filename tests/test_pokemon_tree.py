import json
import shutil
import subprocess

import pytest

from pokemon.evolve import battles, coevolve

MODULES = battles.DEPS / "showdown/node_modules"
RACE = (battles.HERE / "general/race.js").read_text()
pytestmark = pytest.mark.skipif(
    not (shutil.which("node") and (MODULES / "acorn").exists()),
    reason="needs node and the simulator's packages",
)


def breed(*asks):
    done = subprocess.run(
        ["node", str(battles.HERE / "tree.js"), str(MODULES)],
        input="\n".join(map(json.dumps, asks)), capture_output=True, text=True, check=True,
    )  # fmt: skip
    return [json.loads(x) for x in done.stdout.splitlines()]


def broken(source):
    """Uses the breeder's own check, whose faults the first test pins to known programs."""
    code = f"process.argv[2]={json.dumps(str(MODULES))};console.log(JSON.stringify(require({json.dumps(str(battles.HERE / 'tree.js'))}).broken({json.dumps(source)})))"
    return json.loads(subprocess.run(["node", "-e", code, "x"], capture_output=True, text=True, check=True).stdout)  # fmt: skip


@pytest.mark.parametrize(
    ("source", "fault"),
    [
        ("function act(s) { return s.turn; } module.exports = { act };", None),
        ("function act(s) { return t.turn; }", "unknown name t"),
        ("function act(s) { const a = 1; a = 2; return a; }", "changes a constant a"),
        ("function act(s) { const a = b; const b = 1; return a; }", "too early b"),
        ("function act(s) { return (; }", "syntax"),
    ],
)
def test_programs_that_cannot_run_are_found(source, fault):
    found = broken(source)
    assert found is None if fault is None else fault in found


def test_a_change_is_one_working_edit_and_every_kind_of_edit_happens():
    rows = breed(*[dict(how="change", mother=RACE, father=RACE, seed=s) for s in range(400)])
    assert all(len(r["did"]) == 1 and r["child"] != RACE for r in rows)
    kinds = {r["did"][0]["edit"] for r in rows}
    assert kinds == {
        "whole number", "comparison", "plus or minus", "and or", "min or max", "word", "field", "swap branches",
        "drop a rule", "drop a term", "drop a factor", "drop a condition", "copy a rule", "copy a piece", "add a condition",
    }  # fmt: skip
    assert all(broken(r["child"]) is None for r in rows[:25])
    # The same seed gives the same child, so a run can be repeated.
    again = breed(dict(how="change", mother=RACE, father=RACE, seed=7))[0]
    assert again["child"] == rows[7]["child"]


def test_dropping_a_rule_removes_what_only_that_rule_used():
    source = """function act(s) {
  const spare = 0.5 * s.turn;
  let v = s.active;
  if (s.forced) v += spare;
  return v;
}
module.exports = { act };
"""
    rows = breed(*[dict(how="change", mother=source, father=source, seed=s) for s in range(200)])
    gone = [r["child"] for r in rows if r["did"][0]["edit"] == "drop a rule"]
    assert any("spare" not in c and "forced" not in c for c in gone)
    assert min(map(coevolve.size, gone)) < coevolve.size(source)


def test_mixing_takes_each_difference_from_one_parent():
    one = "if (a.priority > 0 && a.knockout > 0.5) v += 0.4;"
    two = "if (a.wear) v += 2.5 * a.wear * foe.hp;"
    assert one in RACE and two in RACE
    mother = RACE.replace(one, "").replace("0.95 * Math.min(a.heal", "0.11 * Math.min(a.heal")
    father = RACE.replace(two, "")
    rows = breed(*[dict(how="mix", mother=mother, father=father, seed=s) for s in range(60)])
    seen = {(one in c, two in c, "0.11 *" in c) for c in (r["child"] for r in rows)}
    # Two rules and one number that differ are inherited one by one: all eight children appear.
    assert len(seen) == 8
    assert all(broken(r["child"]) is None for r in rows[:10])


def test_mixing_a_program_with_itself_changes_nothing():
    assert breed(dict(how="mix", mother=RACE, father=RACE, seed=1))[0] == dict(child=RACE, did=[])

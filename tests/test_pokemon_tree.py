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


def test_edits_reach_both_sides_of_a_sign_and_signs_next_to_brackets():
    source = """function act(s) {
  const own = s.active, foe = s.foe;
  return (own + 1) * s.turn > (foe + 2) * s.turn ? own : foe;
}
module.exports = { act };
"""
    rows = breed(*[dict(how="change", mother=source, father=source, seed=s) for s in range(300)])
    did = [r["did"][0] for r in rows if r["did"]]
    assert any(d["edit"] == "comparison" and d["new"].strip() == "<" for d in did)
    # The left side of `>` is replaced by another number, and the brackets around it stay whole.
    left = "(own + 1) * s.turn"
    assert any(d["edit"] == "copy a piece" and d["old"] == left for d in did)
    assert all(broken(r["child"]) is None for r in rows[:25])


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


def test_a_sum_from_the_other_parent_keeps_its_meaning():
    def source(x):
        return f"function act(s) {{ return {x}; }}\nmodule.exports = {{ act }};\n"

    whole = "s.turn - (s.unseen + s.active)", "s.turn - s.unseen * s.active"
    rows = breed(
        *[
            dict(how="mix", mother=source(whole[1]), father=source(whole[0]), seed=s)
            for s in range(20)
        ]
    )
    # A child is laid out anew, so only the sum is compared.
    assert {r["child"].split("return ")[1].split(";")[0] for r in rows} == set(whole)


def test_fields_that_replace_each_other_hold_the_same_kind_of_value_on_the_same_thing(tmp_path):
    """The table in tree.js against what the rulebook really gives, on positions from three generations."""
    workers = battles.Workers(tmp_path, 1)
    team = battles.splits("emerald")["train"]
    positions = []
    for rules in ("gen2", "gen3", "gen4"):
        pool = team[:2] if rules == "gen3" else battles.splits("gold")["train"][:2]
        games = [dict(team=pool[0], rival=pool[1], seed=[1, 2, 3, k]) for k in range(6)]
        asked = dict(job="states", rules=rules, turns=300, player=str(battles.HERE / "general/race.js"), against="plan", games=games)  # fmt: skip
        positions += [x for g in workers.ask([asked])[0]["ok"] for x in g]
    seen: dict = {}
    for s in positions:
        things = [("position", s)] + [("Pokemon", m) for m in s["mine"] + s["foes"]]
        things += [("action", a) for a in s["actions"] if a["kind"] == "move"]
        for thing, x in things:
            for field, v in x.items():
                kind = "num" if type(v) in (int, float) else type(v).__name__
                seen.setdefault(field, set()).add((thing, kind))
        for m in s["mine"]:
            for field in m["stats"]:
                seen.setdefault(field, set()).add(("stats", "num"))
    code = f"process.argv[2]={json.dumps(str(MODULES))};console.log(JSON.stringify(require({json.dumps(str(battles.HERE / 'tree.js'))}).GROUPS))"
    groups = json.loads(subprocess.run(["node", "-e", code, "x"], capture_output=True, text=True, check=True).stdout)  # fmt: skip
    want = dict(num="num", bool="bool", word="str")
    checked = 0
    for name, lists in groups.items():
        for group in lists:
            # Stat stages appear only once they change, so the next test covers them.
            shared = [seen[f] for f in group if f in seen and "evasion" not in group]
            if len(shared) > 1:
                assert set.intersection(*shared), group
            for f in group:
                if name in want and f in seen:
                    checked += 1
                    assert any(k == want[name] for _, k in seen[f]), f
    assert checked > 50


def test_damage_to_a_benched_foe_is_a_number_to_the_breeder():
    source = """function act(s) {
  return s.actions[0].against[s.foeActive] > s.turn ? 1 : 0;
}
module.exports = { act };
"""
    rows = breed(*[dict(how="change", mother=source, father=source, seed=s) for s in range(100)])
    did = [r["did"][0] for r in rows if r["did"]]
    assert any(
        d["edit"] == "copy a piece" and d["old"].endswith("against[s.foeActive]") for d in did
    )


def test_a_stat_is_swapped_for_a_stat_and_an_action_field_for_an_action_field():
    source = "function act(s) { return s.mine[0].stats.accuracy + s.actions[0].accuracy; }\nmodule.exports = { act };\n"
    rows = breed(*[dict(how="change", mother=source, father=source, seed=s) for s in range(300)])
    new = {(d["old"], r["child"].count("stats.accuracy"), d["new"]) for r in rows for d in r["did"] if d["edit"] == "field" and d["old"] == "accuracy"}  # fmt: skip
    stats = {n for _, kept, n in new if not kept}
    actions = {n for _, kept, n in new if kept}
    assert stats and stats <= {
        "attack",
        "defense",
        "specialAttack",
        "specialDefense",
        "speed",
        "evasion",
    }
    assert actions and actions <= {
        "damage",
        "knockout",
        "inflictChance",
        "statChance",
        "flinch",
        "heal",
        "cost",
    }


def test_a_new_rule_is_written_only_when_asked_and_uses_only_names_in_sight():
    source = """function act(s) {
  const me = s.mine[s.active], foe = s.foes[s.foeActive];
  function worth(a) {
    let v = a.damage * a.accuracy;
    const left = me.hp - a.cost;
    return v + left;
  }
  // Here `foe` is a number, so a piece such as `foe.hp` may not move in.
  function rest(foe) {
    let x = foe * 2;
    x += 1;
    return x;
  }
  const v = s.actions.map(a => worth(a) + rest(foe.hp));
  return v.indexOf(Math.max(...v));
}
module.exports = { act };
"""
    ask = dict(how="change", mother=source, father=source)
    plain = breed(*[dict(ask, seed=s) for s in range(100)])
    assert "new rule" not in {r["did"][0]["edit"] for r in plain}
    rows = breed(*[dict(ask, seed=s, invents=1) for s in range(300)])
    assert {r["did"][0]["edit"] for r in rows} == {"new rule"}
    assert all(broken(r["child"]) is None for r in rows[:25])
    inside = [r["child"].split("function rest(foe)")[1].split("const v =")[0] for r in rows]
    assert not any("foe." in x for x in inside)
    # Both parts that no other edit can build are there: a comparison of its own, and two conditions joined.
    new = [r["did"][0]["new"] for r in rows]
    assert any(" < " in x or " >= " in x for x in new) and any("&&" in x for x in new)

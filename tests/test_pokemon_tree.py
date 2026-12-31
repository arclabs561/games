import json
import shutil
import subprocess

import pytest

from pokemon.evolve import battles, coevolve
from tests import pokemon_trios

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


def test_fields_that_replace_each_other_hold_the_same_kind_of_value_on_the_same_thing(tmp_path):
    """The table in tree.js against what the rulebook really gives, on positions from three generations."""
    workers = battles.Workers(tmp_path, 1)
    team = pokemon_trios.splits("emerald")["train"]
    positions = []
    for rules in ("gen2", "gen3", "gen4"):
        pool = team[:2] if rules == "gen3" else pokemon_trios.splits("gold")["train"][:2]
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


def test_a_yes_or_no_that_shares_its_name_with_something_else_stays_a_yes_or_no():
    source = """function act(s) {
  const a = s.actions[0], me = s.mine[s.active];
  if (a.attack && me.active && s.myScreens.status) return s.turn;
  return s.unseen + 1;
}
module.exports = { act };
"""
    rows = breed(*[dict(how="change", mother=source, father=source, seed=s) for s in range(400)])
    did = [r["did"][0] for r in rows if r["did"]]
    pieces = [d for d in did if d["edit"] == "copy a piece"]
    numbers = [d["new"] for d in pieces if d["old"] in ("s.turn", "s.unseen", "1")]
    assert numbers and not [
        x for x in numbers for y in ("a.attack", "me.active", "myScreens.status") if y in x
    ]
    assert {"a.attack", "me.active", "s.myScreens.status"} <= {d["old"] for d in pieces}
    # Line 3 holds the three. `s.active` above it is a place and may still become `foeActive`.
    assert not [
        d
        for d in did
        if d["line"] == 3 and d["edit"] == "field" and d["old"] in ("attack", "active")
    ]


def merged(mother, father):
    (row,) = breed(dict(how="merge", mother=mother, father=father, seed=0))
    return row["children"]


def flat(text):
    return "".join(text.split())


def test_every_difference_between_two_programs_becomes_a_gene_of_its_own():
    one = "if (a.priority > 0 && a.knockout > 0.5) v += 0.4;"
    two = "if (a.wear) v += 2.5 * a.wear * foe.hp;"
    number = "0.95 * Math.min(a.heal", "0.11 * Math.min(a.heal"
    assert all(RACE.count(x) == 1 for x in (one, two, number[0]))
    mother = RACE.replace(one, "").replace(*number)
    father = RACE.replace(two, "")
    want = [mother.replace(two, ""), mother.replace(*number[::-1]), RACE.replace(*number)]
    assert sorted(flat(x["child"]) for x in merged(mother, father)) == sorted(map(flat, want))


def test_a_program_merged_with_itself_gives_no_gene():
    assert merged(RACE, RACE) == []


def test_a_sum_from_the_other_program_keeps_its_meaning():
    def source(x):
        return f"function act(s) {{ return {x}; }}\nmodule.exports = {{ act }};\n"

    (child,) = merged(source("s.turn - s.unseen"), source("s.turn - (s.unseen + s.active)"))
    assert flat(child["child"]) == flat(source("s.turn - (s.unseen + s.active)"))


def test_a_rule_brings_the_helpers_that_it_needs():
    mother = """function act(s) {
  let v = 0;
  if (s.turn > 3) v += 1;
  return v;
}
module.exports = { act };
"""
    father = """const HALF = 0.5;
function danger(s) { return s.unseen * HALF; }
function act(s) {
  let v = 0;
  if (s.turn > 3) v += 1;
  const fear = danger(s);
  if (fear > 1) v -= fear;
  return v;
}
module.exports = { act };
"""
    (child,) = merged(mother, father)
    assert flat(child["child"]) == flat(father)
    assert broken(child["child"]) is None


def loop(*rules):
    body = "\n".join(f"    v += {r};" for r in rules)
    return f"function act(s) {{\n  let best = 0, top = -9;\n  s.actions.forEach((a, k) => {{\n    let v = 0;\n{body}\n    if (v > top) {{\n      top = v;\n      best = k;\n    }}\n  }});\n  return best;\n}}\nmodule.exports = {{ act }};\n"


def test_rules_inside_a_loop_are_differences_of_their_own():
    one, two, three = "1.5 * a.damage", "0.3 * a.heal", "2.0 * a.knockout"
    kids = {flat(x["child"]) for x in merged(loop(one, two), loop(one, three))}
    assert kids == {flat(loop(one)), flat(loop(one, two, three))}


def test_a_child_has_each_rule_of_either_parent_half_the_time():
    mother, father = (loop(*(f"{w} * a.{k}" for k in some)) for w, some in ((1.5, ("damage", "heal", "uses", "drain", "recoil")), (0.4, ("knockout", "accuracy", "priority", "wear", "damage"))))  # fmt: skip
    rules = [{x for x in t.split("\n") if "+= " in x} for t in (mother, father)]
    asks = [dict(how="mate", mother=mother, father=father, seed=k) for k in range(80)]
    kids = [x["child"] for x in breed(*asks)]
    assert all(broken(k) is None for k in kids[:5])
    has = [{x.strip() for x in k.split("\n") if "+= " in x} for k in kids]
    # A random rule may differ from one of the other parent only in its number. That number is then the difference.
    for x in rules[0] ^ rules[1]:
        assert 20 <= sum(x.strip() in h for h in has) <= 60, x

import json
import shutil
import subprocess
from collections import Counter

import numpy as np
import pytest

from pokemon.evolve import grow

FACTS = grow.Facts(
    [
        dict(
            turn=t, forced=t % 5 == 0, unseen=t % 3, active=0, foeActive=0, give=[[0.1 * t]], take=[[0.2]], faster=[[1]],
            mine=[dict(hp=1 / (t + 1), fainted=False, status="burn" if t % 2 else "none"), dict(hp=0.5, fainted=t % 2 == 0, status="none")],
            foes=[dict(hp=t / 9, fainted=False, status="none")], foeMoves=[dict(kind="move", damage=0.3 * t), dict(kind="move", damage=0.1)],
            actions=[dict(kind="move", damage=0.1 * t, uses=30), dict(kind="move", damage=0.4, uses=5), dict(kind="switch", to=1), dict(kind="switch", to=0)],
        )
        for t in range(9)
    ]
)  # fmt: skip


def node(folder, code):
    (folder / "player.js").write_text(code)
    return subprocess.run(["node", str(folder / "player.js")], capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip


def grower(seed=0):
    return grow.Grower(FACTS, np.random.default_rng(seed))


def test_what_is_shown_can_be_read_back():
    g = grower()
    for _ in range(300):
        x = g.player()[-1]
        assert grow.parse(grow.show(x), FACTS) == x


def test_every_random_tree_and_every_change_is_whole_and_uses_what_it_looks_over():
    g, kinds = grower(1), Counter()
    x = g.player()
    for k in range(600):
        if k % 20 == 0:
            x = g.player()
        x, did = g.mutate(x)
        kinds[did["kind"]] += 1
        assert grow.sound(x) and grow.size(x) <= grow.MOST and not grow.free(x)
        assert grow.kind(x[-1]) == grow.ACT
    assert all(kinds[k] > 40 for k in grow.CHANGES), kinds


def test_a_child_gets_each_difference_from_either_parent_half_the_time():
    a = grow.parse("(best (+ a.damage (* a.uses 0.5)))", FACTS)
    b = grow.parse("(best (+ me.hp (* a.uses 0.7)))", FACTS)
    kids = Counter(grow.show(grower(k).mate(a, b)[0]) for k in range(400))
    assert len(kids) == 4 and min(kids.values()) > 70


def test_a_fact_that_never_varies_is_not_there_and_sizes_are_noted():
    assert ("i", "fainted") in FACTS.known and ("me", "fainted") not in FACTS.known
    assert FACTS.known["a", "uses"]["size"] == 30 and FACTS.known["a", "damage"]["size"] == 1


@pytest.mark.parametrize("text", ["(best me.hp)", "(+ me.hp", "(best (sum j a.damage))", "(fly 1)", "nan", "(< 1 2 3)", "(+ 1 (< 1 2))", "me.wings"])  # fmt: skip
def test_what_is_no_branch_is_refused(text):
    good, faults = grow.read(f"BRANCH: {text}", grow.ACT if "best" in text else grow.NUM, (), FACTS)
    assert not good and len(faults) == 1


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_program_does_what_the_tree_says(tmp_path):
    state = dict(turn=2, forced=False, active=0, foeActive=0, unseen=0, give=[[0.7]], take=[[0.1]], faster=[[0]], mine=[dict(hp=0.4, fainted=False, status="burn"), dict(hp=0.9, fainted=False, status="none")],
                 foes=[dict(hp=0.5, fainted=False, status="none")], foeMoves=[dict(kind="move", damage=0.9), dict(kind="move", damage=0.2)],
                 actions=[dict(kind="move", damage=0.1, uses=30), dict(kind="move", damage=0.4, uses=5), dict(kind="switch", to=1)])  # fmt: skip
    # Worked out by hand: which action each one takes. The damage of their moves is divided by its usual size, 1.9.
    want = {
        "(best a.damage)": 1,
        "(best a.uses)": 0,
        "(best to.hp)": 2,
        "(when (< me.hp (most m m.damage)) (best to.hp) (best a.damage))": 2,
        "(when (< me.hp (least m m.damage)) (best to.hp) (best a.damage))": 1,
        "(when me.status=burn (best (- 0 a.damage)) (best a.damage))": 2,
        "(best (if (< a.damage give[me,foe]) (- 0.3 a.damage) 9))": 2,
        "(best (* a.damage (count i (< i.hp 0.5))))": 1,
    }
    for text, pick in want.items():
        tree = ["player", ["number", 0.0], ["number", 0.0], grow.parse(text, FACTS)]
        code = grow.program(tree) + f"console.log(module.exports.act({json.dumps(state)}, {{}}));"
        assert int(node(tmp_path, code)) == pick, text


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_memory_lasts_from_choice_to_choice(tmp_path):
    # The first memory counts the choices. From the third on, the last action is best.
    count = ["+", ["memory", 0], ["number", 1.0]]
    act = grow.parse("(when (< 2 memory[0]) (best (- 0 a.damage)) (best a.damage))", FACTS)
    code = grow.program(["player", count, ["number", 0.0], act])
    code += "const s = {turn: 0, active: 0, foeActive: 0, mine: [], foes: [], foeMoves: [], actions: [{damage: 2}, {damage: 1}]}, notes = {}; console.log([1, 2, 3, 4].map(() => module.exports.act(s, notes)).join());"
    assert node(tmp_path, code) == "0,0,1,1"


def test_actions_that_are_rated_alike_take_turns(tmp_path):
    state = lambda t: dict(turn=t, forced=False, active=0, foeActive=0, actions=[dict(damage=x) for x in (0, 0, 0, 0)])  # noqa: E731  # fmt: skip
    tree = ["player", ["number", 0.0], ["number", 0.0], grow.parse("(best a.damage)", FACTS)]
    file = tmp_path / "p.js"
    file.write_text(grow.program(tree))
    code = f"const p = require({json.dumps(str(file))}); console.log({json.dumps([state(t) for t in range(4)])}.map(s => p.act(s, {{}})).join())"
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "0,1,2,3"

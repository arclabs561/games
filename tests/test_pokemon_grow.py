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
            turn=t, forced=t % 5 == 0, stuck=t % 3 == 0, unseen=t % 3, active=0, foeActive=0, give=[[0.1 * t]], take=[[0.2]], faster=[[1]],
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


def player(act, sends="(best to.hp)"):
    return ["player", ["number", 0.0], ["number", 0.0], *(grow.parse(x, FACTS) for x in (act, sends))]  # fmt: skip


def grower(seed=0):
    return grow.Grower(FACTS, np.random.default_rng(seed))


def test_what_is_shown_can_be_read_back():
    g = grower()
    for _ in range(300):
        for x in g.player()[-2:]:
            assert grow.parse(grow.show(x), FACTS) == x


def test_every_random_tree_and_every_change_is_whole_and_uses_what_it_looks_over():
    g, kinds = grower(1), Counter()
    x = g.player()
    for k in range(900):
        if k % 20 == 0:
            x = g.player()
        x, did = g.mutate(x)
        kinds[did["kind"]] += 1
        assert grow.sound(x) and grow.size(x) <= grow.MOST and not grow.free(x)
        assert grow.kind(x[-1]) == grow.kind(x[-2]) == grow.ACT
    assert all(kinds[k] > 40 for k in grow.CHANGES), kinds


def test_a_child_gets_each_difference_from_either_parent_half_the_time():
    a = grow.parse("(best (+ a.damage (* a.uses 0.5)))", FACTS)
    b = grow.parse("(best (+ me.hp (* a.uses 0.7)))", FACTS)
    kids = Counter(grow.show(grower(k).mate(a, b)[0]) for k in range(400))
    assert len(kids) == 4 and min(kids.values()) > 70


def test_what_to_do_and_whom_to_send_in_are_inherited_and_changed_apart():
    a, b = player("(best a.damage)", "(best to.hp)"), player("(best a.uses)", "(best give[to,foe])")
    kids = Counter(grow.show(grower(k).mate(a, b)[0]) for k in range(400))
    assert len(kids) == 4 and min(kids.values()) > 70
    long = player("(best (+ a.damage (+ a.uses (+ me.hp (+ a.damage a.uses)))))")
    places = Counter(grower(k).mutate(long)[1]["at"][0] for k in range(300))
    assert set(places) == {3, 4} and 90 < places[4] < 210


def test_only_what_differs_among_those_who_can_come_in_is_used_for_that():
    g = grower()
    drawn = [Counter(g.facts.draw(g.rng, grow.NUM, scope)[1] for _ in range(300)) for scope in (("a",), (grow.FORCED, "a"))]  # fmt: skip
    # In these positions the actions have damage after a faint too, but in real ones they do not.
    real = grow.Facts([dict(turn=t, forced=t % 2 == 1, unseen=0, active=0, foeActive=0, mine=[dict(hp=0.1 * t), dict(hp=0.5)], foes=[dict(hp=1.0)], foeMoves=[],
                            actions=[dict(to=0), dict(to=1)] if t % 2 else [dict(damage=0.1), dict(damage=0.3)]) for t in range(8)])  # fmt: skip
    after = Counter(tuple(real.draw(g.rng, grow.NUM, (grow.FORCED, "a"))[:3]) for _ in range(300))
    before = Counter(tuple(real.draw(g.rng, grow.NUM, ("a",))[:3]) for _ in range(300))
    assert ("fact", "a", "damage") in before and ("fact", "a", "damage") not in after
    assert ("fact", "to", "hp") in after and ("fact", "to", "hp") not in before and all(drawn)


def test_the_player_knows_which_question_it_answers(tmp_path):
    x, forced = player("(best a.damage)"), ["fact", "s", grow.FORCED]
    x[3], x[4] = ["when", forced, x[4], x[3]], ["when", forced, x[4], x[3]]
    assert grow.simplify(x) == player("(best a.damage)", "(best to.hp)")
    state = dict(turn=0, active=0, foeActive=0, mine=[dict(hp=0.4), dict(hp=0.9)], foes=[], foeMoves=[], actions=[dict(damage=1, to=0), dict(damage=0, to=1)])  # fmt: skip
    code = grow.program(player("(best a.damage)")) + "".join(f"console.log(module.exports.act({json.dumps(state | dict(forced=f))}, {{}}));" for f in (False, True))  # fmt: skip
    assert node(tmp_path, code) == "0\n1"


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
        tree = player(text)
        code = grow.program(tree) + f"console.log(module.exports.act({json.dumps(state)}, {{}}));"
        assert int(node(tmp_path, code)) == pick, text


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_memory_lasts_from_choice_to_choice(tmp_path):
    # The first memory counts the choices. From the third on, the last action is best.
    count = ["+", ["memory", 0], ["number", 1.0]]
    act = grow.parse("(when (< 2 memory[0]) (best (- 0 a.damage)) (best a.damage))", FACTS)
    code = grow.program(["player", count, ["number", 0.0], act, act])
    code += "const s = {turn: 0, active: 0, foeActive: 0, mine: [], foes: [], foeMoves: [], actions: [{damage: 2}, {damage: 1}]}, notes = {}; console.log([1, 2, 3, 4].map(() => module.exports.act(s, notes)).join());"
    assert node(tmp_path, code) == "0,0,1,1"


def test_actions_that_are_rated_alike_take_turns(tmp_path):
    state = lambda t: dict(turn=t, forced=False, active=0, foeActive=0, actions=[dict(damage=x) for x in (0, 0, 0, 0)])  # noqa: E731  # fmt: skip
    tree = player("(best a.damage)")
    file = tmp_path / "p.js"
    file.write_text(grow.program(tree))
    code = f"const p = require({json.dumps(str(file))}); console.log({json.dumps([state(t) for t in range(4)])}.map(s => p.act(s, {{}})).join())"
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "0,1,2,3"


@pytest.mark.parametrize(
    "before, after",
    [
        ("(when s.stuck (when s.stuck (best a.uses) (best a.damage)) (best to.hp))", "(when s.stuck (best a.uses) (best to.hp))"),
        ("(when s.stuck (best a.uses) (when (not s.stuck) (best to.hp) (best a.damage)))", "(when s.stuck (best a.uses) (best to.hp))"),
        ("(best (if (and s.stuck me.status=burn) (if me.status=burn a.uses 1) a.damage))", "(best (if (and s.stuck me.status=burn) a.uses a.damage))"),
        ("(best (if (or s.stuck me.status=burn) a.uses (if s.stuck 1 a.damage)))", "(best (if (or s.stuck me.status=burn) a.uses a.damage))"),
        ("(best (if (< me.hp a.uses) a.damage a.damage))", "(best a.damage)"),
        ("(best (if (not (not s.stuck)) a.uses 1))", "(best (if s.stuck a.uses 1))"),
        ("(best (if (and s.stuck s.stuck) a.uses 1))", "(best (if s.stuck a.uses 1))"),
        ("(best (if (or (< 1 2) s.stuck) a.uses 1))", "(best a.uses)"),
        ("(best (+ a.uses (if (< (+ 1 2) 2) me.hp (* 2 3))))", "(best (+ a.uses 6))"),
        ("(best (+ a.uses (- me.hp me.hp)))", "(best (+ a.uses 0))"),
        ("(best (if (< a.uses a.uses) 1 a.damage))", "(best a.damage)"),
        # What must stay: a product may be infinite, q alone settles nothing for p, and a list has to use its variable.
        ("(best (- (* a.uses a.uses) (* a.uses a.uses)))", None),
        ("(best (if (and s.stuck (not s.stuck)) a.uses 1))", None),
        ("(best (- a.uses a.uses))", None),
        ("(best (if (< 2 1) a.uses me.hp))", None),
        # The variable of an inner list is another one than that of the outer list.
        ("(best (+ a.uses (sum i (if i.fainted (sum i (if i.fainted i.hp 1)) 0))))", None),
        ("(best (if (< a.damage 1) (+ a.uses (sum a (if (< a.damage 1) a.uses 0))) 1))", None),
        ("(best (+ a.uses (sum i (if i.fainted (sum m (if i.fainted m.damage 1)) 0))))", "(best (+ a.uses (sum i (if i.fainted (sum m m.damage) 0))))"),
    ],
)  # fmt: skip
def test_what_can_never_matter_is_left_out(before, after):
    assert grow.simplify(grow.parse(before, FACTS)) == grow.parse(after or before, FACTS)


def plant(g, x, conditions):
    """Repeats conditions all over a tree, so that there is something to leave out."""
    for _ in range(12):
        at, old, scope = g.pick(list(grow.walk(x))) if g.rng.random() < 0.9 else ((3,), x[3], ())
        k, some = grow.kind(old), [c for c in conditions if grow.free(c) <= {*scope}]
        if not some or at[0] <= grow.MEMORY and len(at) == 1 and g.rng.random() < 0.5:
            continue
        c, d = g.pick(some), g.pick(some)
        if k == grow.YES:
            new = g.pick([["and", c, old], ["or", c, old], ["and", old, c], ["or", old, old], ["not", ["not", old]]])  # fmt: skip
        else:
            word = "when" if k == grow.ACT else "if"
            new = g.pick([[word, c, old, old], [word, c, [word, d, old, g.grow(k, scope, 1)], old], [word, c, old, [word, c, g.grow(k, scope, 1), old]]])  # fmt: skip
            if k == grow.NUM and g.rng.random() < 0.3:
                leaf = g.facts.draw(g.rng, grow.NUM, scope)
                new = g.pick([["+", old, ["-", leaf, leaf]], ["*", old, ["+", ["number", 0.1], ["number", 0.2]]], ["-", old, old]])  # fmt: skip
        y = grow.put(x, at, new)
        x = y if grow.sound(y) else x
    return x


def positions(rng, many):
    """Positions with few different numbers, so that ties are common, and with fields that are absent or no number."""
    pick = lambda *some: some[rng.integers(len(some))]  # noqa: E731
    num = lambda: pick(0, 0.5, 1, 1, 2, float("nan"), None, True, 1e308)  # noqa: E731
    some = lambda make, least=0: [make() for _ in range(rng.integers(least, 4))]  # noqa: E731
    mon = lambda: dict(hp=num(), fainted=pick(True, False, None), status=pick("burn", "none", None))  # noqa: E731
    act = lambda: dict(kind="move", damage=num(), uses=num()) if rng.random() < 0.7 else dict(kind="switch", to=pick(0, 1, 5))  # noqa: E731  # fmt: skip
    table = lambda: [[num() for _ in range(3)] for _ in range(3)]  # noqa: E731
    return [dict(turn=t, forced=pick(True, False, None), stuck=pick(True, False, None), unseen=num(), active=0, foeActive=0, give=table(), take=table(), faster=table(),
                 mine=some(mon, 1), foes=some(mon), foeMoves=some(lambda: dict(kind="move", damage=num())), actions=some(act, 1)) for t in range(many)]  # fmt: skip


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_a_simplified_player_chooses_and_remembers_the_same(tmp_path):
    g, pairs, smaller = grower(3), [], 0
    for k in range(300):
        x = g.player()
        x[1], x[2] = g.grow(grow.NUM), g.grow(grow.NUM)
        for _ in range(int(g.rng.integers(30))):
            x = g.mutate(x, dict(copy=3, wrap=3))[0]
        if k % 4:
            x = plant(g, x, [w[1] for w in grow.walk(x) if grow.kind(w[1]) == grow.YES][:2] + [g.grow(grow.YES, deep=2), grow.parse("(< 1 2)", FACTS), grow.parse("(< memory[0] 1)", FACTS)])  # fmt: skip
        y = grow.simplify(x)
        assert grow.sound(y) and grow.size(y) <= grow.size(x)
        smaller += grow.size(y) < grow.size(x)
        pairs.append([grow.program(x), grow.program(y)])
    assert smaller > 150
    wrap = lambda code: f"(() => {{ const module = {{}};\n{code}return module.exports.act; }})()"  # noqa: E731
    players = ",".join(f"[{wrap(a)},{wrap(b)}]" for a, b in pairs)
    states = json.dumps(positions(g.rng, 60))
    code = f"""const states = {states};
[{players}].forEach((pair, p) => {{
  const notes = [{{}}, {{}}];
  states.forEach((s, t) => {{
    const [a, b] = pair.map((act, k) => [act(s, notes[k]), String(notes[k].m0), String(notes[k].m1)].join());
    if (a !== b) {{ console.log(`player ${{p}} position ${{t}}: ${{a}} but ${{b}}`); process.exit(); }}
  }});
}});"""
    assert node(tmp_path, code) == ""


def test_a_fact_is_drawn_more_if_it_tells_what_comes_of_an_action():
    # In these battles `damage` takes that much health from the opponent, and nothing else does anything.
    rng, battles = np.random.default_rng(0), []
    for _ in range(300):
        foe, battle = 1.0, []
        for _ in range(4):
            some: list[dict] = [
                dict(damage=x, noise=float(rng.random()), sort=str(rng.integers(3)))
                for x in rng.choice([0, 0.1, 0.2, 0.3], 3).tolist()
            ]
            pick = int(rng.integers(3))
            battle.append(
                dict(
                    turn=1,
                    forced=False,
                    unseen=0,
                    active=0,
                    foeActive=0,
                    mine=[dict(hp=1.0)],
                    foes=[dict(hp=foe)],
                    foeMoves=[],
                    actions=some,
                    picked=pick,
                )
            )
            foe -= some[pick]["damage"]
        battles.append(battle)
    bits = grow.told(battles)
    assert bits["a", "damage"] > 0.2 > 0.02 > max(bits["a", "noise"], bits["a", "sort"])
    positions = [s for b in battles for s in b]
    plain, taught = grow.Facts(positions).known, grow.Facts(positions, bits).known
    total = lambda known: sum(x["often"] for (v, _), x in known.items() if v == "a")  # noqa: E731
    assert total(taught) == pytest.approx(total(plain))
    assert taught["a", "damage"]["often"] > 1.8 * plain["a", "damage"]["often"]
    # What tells nothing yet is still drawn, as it may matter to a better player.
    assert taught["a", "noise"]["often"] > 0.45 * plain["a", "noise"]["often"]

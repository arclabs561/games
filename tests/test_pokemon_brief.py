import re

import numpy as np

from pokemon.evolve import battles, brief, tune

SOURCE = tune.BASE.read_text()


def test_the_largest_number_change_comes_first_with_its_line():
    places = tune.genes(SOURCE)
    moves = np.zeros(len(places))
    moves[3], moves[7] = 0.9, 0.3
    found = brief.moved(SOURCE, tune.build(SOURCE, places, moves))
    a, b = places[3]
    assert len(found) == 2
    assert found[0].startswith(f"{float(SOURCE[a:b]):g} to ")


def test_a_trace_finds_the_first_different_action(tmp_path):
    # The child is its parent with one rule changed: it always uses its first move.
    old, new = tmp_path / "old.js", tmp_path / "new.js"
    old.write_text(SOURCE)
    new.write_text(
        SOURCE + "\nconst was = module.exports.choose;\nmodule.exports.choose = side => {"
        "const r = side.activeRequest; return r.active && !r.active[0].moves[0].disabled && "
        '!r.forceSwitch ? "move 1" : was(side);};\n'
    )
    teams = battles.splits("emerald")
    games = battles.matchups(teams["train"], 3, "trace-test")
    ask = dict(rules=teams["rules"], turns=300, against="plan", games=games, player=str(new))
    workers = battles.Workers(tmp_path, 1)
    traced, played, self_same = workers.ask(
        [
            dict(ask, job="trace", parent=str(old)),
            dict(ask, job="match"),
            dict(ask, job="trace", parent=str(new)),
        ]
    )
    assert self_same["ok"] == [None] * len(games)
    rows = [(x, r) for x, r in zip(traced["ok"], played["ok"], strict=True) if x]
    assert rows
    for x, result in rows:
        assert x["child"] != x["parent"]
        assert x["childWon"] == result[0]
        # Private lines give exact HP; the public log gives percentages.
        assert not any("|split|" in y for y in x["before"])
        assert all(int(m) == 100 for y in x["before"] for m in re.findall(r"\|\d+/(\d+)", y))


def test_a_patch_holds_only_the_changed_lines():
    text, lines = brief.patch("a\nb\nc", "a\nd\nc\ne")
    assert lines == 3
    assert [x for x in text.splitlines()[2:] if x[0] in "+-"] == ["-b", "+d", "+e"]


def test_only_later_rounds_ask_for_a_patch():
    assert "cp parent.js 1.js" in brief.guide("", "x", [1], 0, brief.PATCH)
    assert "cp parent.js 1.js" not in brief.guide("", "x", [1], 0, brief.FRESH)

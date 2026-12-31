import shutil
import subprocess

import pytest

from pokemon.evolve import battles, check_general
from tests import pokemon_trios

RACE = (battles.HERE / "general/race.js").read_text()
pytestmark = pytest.mark.skipif(
    not (shutil.which("prettier") and (battles.DEPS / "showdown").exists()),
    reason="needs prettier and the local simulator",
)


def test_formatting_keeps_every_number_and_names_a_syntax_error(tmp_path):
    from pokemon.evolve import tune

    file = tmp_path / "1.js"
    file.write_text(RACE.replace("\n", "\n\n\n").replace("  ", "      "))
    assert check_general.tidy(file) is None
    text = file.read_text()
    assert "\n\n\n" not in text
    assert [text[i:j] for i, j in tune.genes(text)] == [RACE[i:j] for i, j in tune.genes(RACE)]
    file.write_text(RACE.replace("return value", "return value ("))
    assert "SyntaxError" in (check_general.tidy(file) or "")


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ("const me = s.mine[i]", "const mine = s.mine[i]", "me"),
        ("return v + 0.02", "if (v === NaN) v = 0;\n    return v + 0.02", "NaN"),
        ("return v + 0.02", "return v;\n    v = 1;\n    return v + 0.02", "nreachable"),
    ],
)
def test_the_linter_finds_mistakes_in_the_code(tmp_path, old, new, said):
    file = tmp_path / "1.js"
    file.write_text(RACE)
    assert check_general.lint(file) == []
    assert old in RACE
    file.write_text(RACE.replace(old, new))
    faults = check_general.lint(file)
    assert any(said in x for x in faults), faults


def test_every_state_field_in_the_writers_table_exists():
    code = (battles.HERE / "rulebook.js").read_text()
    guide = (battles.HERE / "state.md").read_text()
    table = guide[guide.index("| Field |") : guide.index("An action is")]
    names = subprocess.run(
        ["grep", "-oE", "`[a-zA-Z]+`"], input=table, capture_output=True, text=True
    ).stdout.split()
    assert len(names) > 25
    assert [n for n in names if n.strip("`") not in code] == []


def test_a_word_field_used_as_yes_or_no_is_a_fault(tmp_path):
    # Three of the eight programs that began P127 cut the expected damage after every move this way.
    file = tmp_path / "1.js"
    good = 'if (a.screen !== "none" && s.myScreens.status) x = a.returns === "none" ? 1 : 2;'
    bad = "const x = a.screen ? 0.75 : 1;\nif (!m.status) y = a.heal && a.returns;\nz = a.inflicts || 1;"
    file.write_text(f"function f(a, s, m) {{ let x, y, z; {good} return [x, y, z]; }} module.exports = f;")  # fmt: skip
    assert check_general.lint(file) == []
    file.write_text(f"function f(a, m) {{ let y, z; {bad} return [x, y, z]; }} module.exports = f;")
    faults = check_general.lint(file)
    assert [f.split("`")[1] for f in faults] == ["screen", "status", "inflicts"]


@pytest.mark.parametrize(
    ("line", "wrong"),
    [
        ("return s.mine[0].hpp", ["hpp"]),
        ("const {hp, wears} = s.mine[0]; return hp + wears", ["wears"]),
        ("const own = {odds: 1}; own.sum = 2; return own.odds + own.sum + s.mine.length", []),
    ],
)
def test_a_field_that_no_state_has_is_a_fault(tmp_path, line, wrong):
    # It would be undefined, which turns scores into NaN without an error.
    file = tmp_path / "1.js"
    file.write_text(f"module.exports = {{act: s => {{ {line}; }}}};")
    faults = check_general.lint(file)
    assert [f.split("`")[1] for f in faults] == wrong


def test_the_guide_explains_every_field_of_real_positions(tmp_path):
    """The check above takes its list of fields from the guide."""
    t = pokemon_trios.splits("gold")
    ask = dict(job="states", rules=t["rules"], turns=300, player=str(battles.HERE / "general/race.js"), against="plan", games=pokemon_trios.matchups(t["train"], 3, "guide"))  # fmt: skip
    [got] = battles.Workers(tmp_path, 1).ask([ask])
    assert pokemon_trios.unexplained(got["ok"], (battles.HERE / "state.md").read_text()) == []

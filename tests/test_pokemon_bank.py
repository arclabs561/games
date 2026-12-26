import json

import numpy as np
import pytest

from pokemon.evolve import bank, battles

RACE = (battles.HERE / "general/race.js").read_text()
needs = pytest.mark.skipif(not (battles.DEPS / "showdown").exists(), reason="needs the simulator")


def test_a_difference_turns_one_program_into_the_other():
    base = "let a = 1.5;\nif (a > 1) go(a);\nreturn a;"
    for child in (
        base,
        base.replace("1.5", "2"),
        base.replace("if (a > 1) ", ""),
        "x" + base + "y",
        "",
    ):
        assert bank.apply(base, bank.spans(base, child)) == child


def test_edits_fit_together_in_any_order_and_still_fit_after_others_went_in():
    base = "one two three four five"
    a, b = bank.spans(base, "one 2222 three four five"), bank.spans(base, "one two three five")
    assert not bank.clash(a, b)
    assert bank.apply(base, a + b) == bank.apply(base, b + a) == "one 2222 three five"
    assert bank.apply(bank.apply(base, a), bank.move(b, a)) == "one 2222 three five"
    assert bank.clash(a, bank.spans(base, "one three four five"))


def test_clashing_edits_are_never_drawn_together():
    clashes = np.zeros((4, 4), bool)
    clashes[0, 1] = clashes[1, 0] = True
    x = bank.draw(np.random.default_rng(0), clashes, np.full(4, 0.9), 500)
    assert not (x[:, 0] & x[:, 1]).any()
    # Neither side of the clash is favoured, and the others are left alone.
    assert abs(x[:, 0].mean() - x[:, 1].mean()) < 0.1 and x[:, 2].mean() > 0.8


def test_a_good_edit_is_found_beside_harmful_ones():
    rng = np.random.default_rng(1)
    true = np.full(60, -4.0)
    true[7] = 3
    a, b = np.eye(60) / 9, np.full(60, -2 / 9)
    x, group = rng.random((3000, 60)) < 0.05, np.repeat(np.arange(60), 50)
    # Each group met other opponents, which matters far more than any edit.
    y = x @ true + rng.normal(0, 30, 60)[group] + rng.normal(0, 7, 3000)
    bank.update(a, b, x, y, group)
    m, s = bank.solve(a, b)
    assert np.flatnonzero(m > s).tolist() == [7]
    assert abs(m - true).max() < 5 * s.max() and s.max() < 1
    p = bank.shares(m, s, 3)
    assert p.argmax() == 7 and p.max() <= 0.5


@needs
def test_a_small_run_goes_through_and_continues(tmp_path, monkeypatch):
    for name, value in dict(BANK=12, ROUNDS=2, GROUPS=2, GROUP=6, SLOTS=4, CHECK=8, WATCH=9, BREEDS=2).items():
        monkeypatch.setattr(bank, name, value)
    source = tmp_path / "race.js"
    source.write_text(RACE)
    start = tmp_path / "start.json"
    start.write_text(f'{{"race": {{"program": "{source}", "edits": []}}}}')
    for until in (1, 2):
        bank.run(tmp_path / "out", start, until, 3)
    assert len((tmp_path / "out/log.jsonl").read_text().splitlines()) == 2
    assert len(json.loads((tmp_path / "out/states.json").read_text())) == 9 * len(battles.GAMES)
    kinds = [json.loads(x) for x in (tmp_path / "out/contests.jsonl").open()]
    assert {x["generation"] for x in kinds} == {0, 1}
    # Two cycles of two generations of two knockouts, with 31 contests each.
    assert sum(x["game"] == "gold" for x in kinds) == 2 * 2 * 2 * 31

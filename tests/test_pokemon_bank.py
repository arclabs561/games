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


def judged(true, clashes=None, broken=(), meet=None):
    """Judge made-up edits with known effects. A contest's gap has the spread seen in real ones, and most are zero."""
    rng, n = np.random.default_rng(1), len(true)

    def measure(live, contests, taken):
        x = rng.normal(
            [[meet(i, taken) if meet else true[i]] for i in live], 7, (len(live), contests)
        )
        return x, np.full(len(live), 0.25), np.isin(live, broken)

    none = np.zeros((n, n), bool)
    return bank.judge(
        none if clashes is None else clashes, np.zeros(n), measure, lambda taken: True
    )


def test_a_good_edit_is_found_beside_harmful_ones():
    true = np.full(200, -2.0)
    true[7], true[70] = 3, 2
    taken, live, m, s = judged(true)
    assert sorted(taken) == [7, 70] and not set(live) & set(taken)
    assert abs(m[taken] - true[taken]).max() < 1 and s[taken].max() < 1


def test_no_edit_goes_in_when_none_helps():
    assert judged(np.full(200, -2.0))[0] == []


def test_edits_that_clash_or_crash_do_not_go_in():
    true = np.full(40, -2.0)
    true[[3, 4, 5]] = 5, 4, 6
    clashes = np.zeros((40, 40), bool)
    clashes[3, 4] = clashes[4, 3] = True
    assert judged(true, clashes, broken=[5])[0] == [3]


def test_an_edit_that_only_repeats_another_stays_out():
    # Two cures for the same fault help when alone, and the second adds nothing to the first.
    # The first must go in a round earlier. Two that become clear in the same round both go in, a known limit.
    true = np.full(40, -2.0)
    true[[3, 4]] = 5, 0.6
    taken, *_ = judged(true, meet=lambda i, taken: -0.5 if i == 4 and 3 in taken else true[i])
    assert taken == [3]


@needs
def test_a_small_run_goes_through_and_continues(tmp_path, monkeypatch):
    for name, value in dict(BANK=12, ROUNDS=2, BATTLES=200, CHECK=8, WATCH=9, BREEDS=2).items():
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

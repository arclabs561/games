"""The benchmark of the evolution loop, with real battles and saved replies in place of a language model."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pokemon.evolve import battles, bench

needs = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir(), reason="Requires frontier-setup"
)

RACE = (battles.HERE / "general/race.js").read_text()
# Always the first action. Random edits mend a wrong sign or number by themselves, but not a missing choice.
RIGHT, WRONG = "return value.indexOf(Math.max(...value));", "return 0;"
TINY = dict(
    GAMES=["gold"], BANK=8, BATTLES=1200, ROUNDS=3, AGAIN=100, CHECK=300, WATCH=8, TALK=300, PAIRS=2, TUNING=20,
    BREEDS=1, OUTSIDE=0, QUESTIONS=0,
)  # fmt: skip


@needs
def test_a_loop_that_mends_the_fault_scores_high_and_one_that_cannot_scores_nothing(tmp_path):
    case = bench.make(
        tmp_path / "cases/idle", RACE.replace(RIGHT, WRONG), RACE, TINY, until=1, contests=150, seed=5,
        line="race", games=["gold"],
    )  # fmt: skip
    (talks := tmp_path / "replies/talks/0-race").mkdir(parents=True)
    (talks / "0-reply.md").write_text(
        "## Edit 1\nIDEA: It ignores the values.\nEXPECT: It takes the best action.\n"
        f"<<<<<<< SEARCH\n{WRONG}\n=======\n{RIGHT}\n>>>>>>> REPLACE\n"
    )
    code = battles.HERE.parent.parent
    # With no replies the run has only its random edits.
    with ThreadPoolExecutor(2) as pool:
        mended, alone = pool.map(
            lambda n: bench.play(code, case, tmp_path / n, 1, 2, f"replay:{tmp_path / n}"), ("replies", "none")
        )  # fmt: skip
    assert mended["fault"] > 3 and mended["regained"] > 0.7
    assert mended["gain"] > alone["gain"] + 3 and mended["fault"] == alone["fault"]
    assert mended["claimed"] > 0 and mended["cpu_minutes"] > 0
    assert (
        "gold" in mended["teams"]
        and json.loads((tmp_path / "replies/score.json").read_text()) == mended
    )


@needs
def test_the_same_seed_gives_the_same_held_out_battles(tmp_path):
    a, b, c = (
        bench.make(tmp_path / n, RACE, None, {}, until=1, contests=6, seed=s, line="race", games=["gold", "blue"])
        for n, s in (("a", 1), ("b", 1), ("c", 2))
    )  # fmt: skip
    slots = [json.loads((x / "slots.json").read_text()) for x in (a, b, c)]
    assert slots[0] == slots[1] != slots[2] and len({x["rules"] for x in slots[0]}) == 2


@needs
def test_other_kinds_of_teams_take_turns_with_random_ones(tmp_path):
    from pokemon.evolve.coevolve import Pool

    a, b = (Pool("gold").team([k, k + 1, k + 2]) for k in (0, 3))
    case = bench.make(
        tmp_path / "a", RACE, None, {}, until=1, contests=16, seed=1, line="race", games=["gold", "blue"],
        found={"human": {"gold": [a, b]}, "strong": {"gold": [b, a], "blue": []}},
    )  # fmt: skip
    kinds = [(x["game"], x["kind"]) for x in json.loads((case / "slots.json").read_text())]
    gold = [k for g, k in kinds if g == "gold"]
    assert gold == ["random", "human", "random", "strong"] * 2
    assert {k for g, k in kinds if g == "blue"} == {"random"}


def test_two_versions_are_compared_case_by_case():
    rng = np.random.default_rng(0)
    rows = [
        dict(version=v, case=f"c{k}", label=n, gain=10 * k + (2 if v == "new" else 0) + rng.normal(0, 0.1))
        for v in ("old", "new") for k in range(4) for n in range(3)
    ]  # fmt: skip
    rows.append(dict(version="new", case="only new", label=0, gain=99))
    got = bench.compare(rows, "old", "new")
    # Cases differ far more than versions do, which must not hide the difference.
    assert got["gain"] == pytest.approx(2, abs=0.2) and got["error"] < 0.2 and set(got["cases"]) == {f"c{k}" for k in range(4)}  # fmt: skip


def test_every_planted_fault_still_fits_its_program():
    for name, (program, old, new) in bench.FAULTS.items():
        # The planner is not in the repository. `make` checks its faults.
        assert old != new and (program == "planner" or RACE.count(old) == 1), name

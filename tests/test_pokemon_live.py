"""The whole loop with a real language model and real battles. It costs a few minutes and some of the model's allowance.

POKEMON_LIVE=sonnet pytest tests/test_pokemon_live.py
"""

import json
import os

import numpy as np
import pytest

from pokemon.evolve import bank, battles

MODEL = os.environ.get("POKEMON_LIVE", "")
RACE = (battles.HERE / "general/race.js").read_text()
# The comment above this line says what it should do, and it now does the opposite: it prefers duels that it loses.
RIGHT, WRONG = "Math.ceil(die) - Math.ceil(kill)", "Math.ceil(kill) - Math.ceil(die)"
SMALL = dict(
    GAMES=["gold"], BANK=40, BATTLES=6000, AGAIN=300, CHECK=400, WATCH=30, TALK=600, PAIRS=8, TUNING=40,
    BREEDS=3, OUTSIDE=0, AHEAD=2, THINK=dict(guesses=2, turns=3, margin=0.05, slip=0.2, sure=1.0),
    MODEL=MODEL,
)  # fmt: skip


@pytest.mark.skipif(not MODEL, reason="POKEMON_LIVE names no model")
def test_a_model_and_evolution_repair_a_program(tmp_path):
    assert RACE.count(RIGHT) == 1
    (tmp_path / "race.js").write_text(RACE.replace(RIGHT, WRONG))
    (start := tmp_path / "start.json").write_text(f'{{"race": {{"program": "{tmp_path / "race.js"}", "edits": []}}}}')  # fmt: skip
    out = tmp_path / "out"
    out.mkdir()
    (out / "settings.json").write_text(json.dumps(SMALL))
    before = {k: getattr(bank, k) for k in SMALL}
    try:
        bank.run(out, start, 2, 5)
    finally:
        for k, v in before.items():
            setattr(bank, k, v)

    def rows(name):
        return [json.loads(x) for x in (out / f"{name}.jsonl").open()]

    # The model answered, and what it wrote was judged beside the other sources.
    costs = rows("costs")
    assert all(x["output_tokens"] > 0 for x in costs if x["part"] == "talk")
    tried = {x["did"][0]["edit"] for x in rows("edits")}
    assert {"model", "tuned"} <= tried and tried & {"number", "comparison", "plus or minus", "drop a term"}, tried  # fmt: skip
    # The last leader clearly beats the first in contests that no choice has seen, and by about what the fault costs.
    s = bank.pickle.loads((out / "state.pkl").read_bytes())
    world, last = s["world"], s["leaders"]["race"]
    world.workers = battles.Workers(tmp_path, 5)
    # Battles alone can also make up for the fault with a second one, so read the printed program too.
    (tmp_path / "right.js").write_text(RACE)
    slots = world.slots(np.random.default_rng(77), s["teams"], np.array([1, 1, 1]) / 3, 600)
    first, new, right = world.scores([out / "players/3.js", out / f"players/{last}.js", tmp_path / "right.js"], slots)  # fmt: skip
    gain, fault = new - first, right - first
    print("gain", gain.mean(), "fault", fault.mean(), "\n", world.source(last))
    assert fault.mean() > 5 and gain.mean() > max(3 * gain.std() / len(gain) ** 0.5, fault.mean() / 2)  # fmt: skip

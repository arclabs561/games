"""The quick event lookup must give the engine's own battles, line for line."""

import os
import random
from pathlib import Path

import pytest

from pokemon import practice
from pokemon.tournament_run import Worker, words

DEPS = Path(os.environ.get("POKEMON_DEPS", practice.DEFAULT_DEPS))


@pytest.mark.skipif(not (DEPS / "showdown/dist/sim").is_dir(), reason="Requires frontier-setup")
@pytest.mark.parametrize("rules", ["gen1", "gen2", "gen3", "gen3rs", "gen4pt"])
def test_battles_match_the_engine(rules, monkeypatch):
    quick = Worker(DEPS)
    monkeypatch.setenv("ENGINE_EVENTS", "1")
    plain = Worker(DEPS)
    rng = random.Random(f"fast-events-{rules}")
    try:
        for i in range(26):
            team, rival = (
                quick.ask(job="generated", rules=rules, banned=[], seed=words(rng, 4), level=50)
                for _ in range(2)
            )
            battle = dict(
                job="play",
                rules=rules,
                turns=300,
                choices="entrant",
                player="short" if i == 25 else "plan",
                rivalPlayer="estimate",
                team=team,
                rival=rival,
                seed=words(rng, 4),
                aiSeed=rng.getrandbits(32),
                trace=True,
            )
            assert quick.ask(**battle) == plain.ask(**battle)
    finally:
        quick.close()
        plain.close()

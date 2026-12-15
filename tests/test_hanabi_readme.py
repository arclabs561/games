"""Check the Hanabi opening against certified human-game records."""

import json
from pathlib import Path

HANABI = Path(__file__).resolve().parents[1] / "hanabi"


def test_opening_counts_games_with_certified_perfect_ceilings():
    # The opening counts games in which two players finished on 23.
    records = (HANABI / "results" / "humans-games.jsonl").read_text().splitlines()
    games = [
        game for game in map(json.loads, records) if game["players"] == 2 and game["score"] == 23
    ]
    perfect = sum(game["ceiling_low"] == 25 for game in games)
    assert all(game["ceiling_low"] == game["ceiling_high"] for game in games)
    assert f"on {perfect} of those {len(games)} games" in (HANABI / "README.md").read_text()

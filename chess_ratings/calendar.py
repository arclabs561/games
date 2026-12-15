"""When does a provisional rating return between games?

The equal-rated opponent model from settle.py, with calendar gaps and the
full volatility update. No player records or fitted models are used.
Run ``python -m chess_ratings.calendar`` to regenerate results/calendar.json.
"""

import json
from collections import Counter
from math import sqrt
from pathlib import Path

from chess_ratings.glicko import (
    NEW,
    PERIODS_PER_DAY,
    PROVISIONAL,
    SCALE,
    START_VOLATILITY,
    WHITE_ADVANTAGE,
    Glicko,
    expected,
    g,
    lichess_game,
)

RESULTS = Path(__file__).with_name("results") / "calendar.json"
OPPONENT_RD = 60.0


def play(player: Glicko, score: float, game: int, gap: float) -> Glicko:
    """Alternate colors, starting with White; the first game has no preceding gap."""
    opponent = Glicko(player.rating, OPPONENT_RD, 0.06)
    days = gap if game else 0.0
    if game % 2:
        return lichess_game(opponent, player, 1 - score, days=(0, days))[1]
    return lichess_game(player, opponent, score, days=(days, 0))[0]


def days_until_provisional(player: Glicko) -> float:
    """Days until this stored deviation grows back to 110, before any new game."""
    return max(0.0, PROVISIONAL**2 - player.deviation**2) / (
        PERIODS_PER_DAY * (player.volatility * SCALE) ** 2
    )


def first_crossings(gap: float, games: int) -> dict:
    """Try every win/draw/loss record, stopping a branch when its RD first falls below 110.

    Counts include all continuations to the named horizon. They are counts of
    records, not their probabilities for a player of any particular strength.
    """
    states = [NEW]
    crossed: Counter[int] = Counter()
    rd, returns = [], []
    for game in range(games):
        continuing = []
        for player in states:
            for score in (0.0, 0.5, 1.0):
                after = play(player, score, game, gap)
                if after.provisional:
                    continuing.append(after)
                else:
                    crossed[game + 1] += 3 ** (games - game - 1)
                    rd.append(after.deviation)
                    returns.append(24 * days_until_provisional(after))
        states = continuing
    return {
        "gap_days": gap,
        "horizon": games,
        "records": 3**games,
        "first_crossing": dict(crossed),
        "uncrossed": len(states),
        "rd_at_first_crossing": [min(rd), max(rd)] if rd else None,
        "hours_until_return": [min(returns), max(returns)] if returns else None,
    }


def repeated_record(gap: float, pattern: tuple[float, ...], limit: int = 5000) -> dict:
    """Follow a specified repeating score pattern through its first crossing."""
    player = NEW
    for game in range(limit):
        player = play(player, pattern[game % len(pattern)], game, gap)
        if not player.provisional:
            return {
                "game": game + 1,
                "elapsed_days": game * gap,
                "rd": player.deviation,
                "volatility": player.volatility,
            }
    raise ValueError(f"no crossing in {limit} games")


def fixed_volatility(gap: float, sigma: float = START_VOLATILITY) -> dict:
    """Uncapped limiting RD for a constant volatility, and the two critical time gaps.

    If x is squared RD in Glicko-2 units, a is information per game and b is
    variance gained during the wait, x' = (x+b)/(1+a*(x+b)). The positive
    fixed point solves a*x*(x+b)=b. These calculations freeze sigma, which
    the real update changes. The actual RD floor is 45 points.
    """
    e = expected(WHITE_ADVANTAGE / SCALE, 0, OPPONENT_RD / SCALE)
    a = g(OPPONENT_RD / SCALE) ** 2 * e * (1 - e)
    daily = PERIODS_PER_DAY * sigma**2
    b = daily * gap
    x = 2 * b / (sqrt(b * b + 4 * b / a) + b) / a if b else 0.0
    threshold = (PROVISIONAL / SCALE) ** 2
    return {
        "postgame_limit_without_floor": SCALE * sqrt(x),
        "pregame_limit_without_floor": SCALE * sqrt(x + b),
        "max_gap_to_cross": a * threshold**2 / (1 - a * threshold) / daily,
        "max_gap_to_stay_below": a * threshold**2 / (1 + a * threshold) / daily,
    }


def findings() -> dict:
    return {
        "opponent_rd": OPPONENT_RD,
        "all_records": [first_crossings(1, 10), first_crossings(7, 11)],
        "fixed_volatility": {str(days): fixed_volatility(days) for days in (1, 7, 21, 25, 30)},
        "repeated_records": {
            str(days): {
                "win_loss": repeated_record(days, (1.0, 0.0)),
                "draws": repeated_record(days, (0.5,)),
            }
            for days in (0, 1, 7, 14, 21, 24, 25, 30)
        },
    }


if __name__ == "__main__":
    RESULTS.write_text(json.dumps(findings(), indent=2) + "\n")

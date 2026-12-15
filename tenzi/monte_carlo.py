"""Tenzi by Monte Carlo, with reservoir sampling.

Plays a million games of Tenzi with the fixed-face strategy (keep the face that is most
common after the first roll, and reroll the rest until all ten dice show it). Two heaps keep
the ten shortest and ten longest games, and reservoir sampling keeps a uniform sample of 100
games, without storing every result.

    uv run python -m tenzi.monte_carlo          # a million games, about 15 seconds
    uv run python -m tenzi.monte_carlo --fast   # a hundred thousand
"""

from __future__ import annotations

import heapq
import random
import sys
import time
from collections import Counter


def tenzi_game(n_dice: int = 10, rng: random.Random | None = None) -> int:
    """Play one Tenzi game. Returns the number of rolls to get all dice matching.

    Strategy: keep the most frequent face after the first roll. On subsequent
    rolls, only reroll dice that don't match the kept face.
    """
    r = rng or random.Random()
    dice = [r.randint(1, 6) for _ in range(n_dice)]
    counts = Counter(dice)
    target, matched = counts.most_common(1)[0]
    rolls = 1

    while matched < n_dice:
        reroll = n_dice - matched
        new_dice = [r.randint(1, 6) for _ in range(reroll)]
        matched += sum(1 for d in new_dice if d == target)
        rolls += 1

    return rolls


class ReservoirSampler[T]:
    """Maintains a uniform random sample of size k from a stream of items.

    Keeps the k items with the largest scores. When each score is an independent
    uniform random number, those k items are a uniform sample of the stream, the same
    distribution as Algorithm R (Vitter, 1985).
    """

    def __init__(self, k: int, rng: random.Random | None = None):
        self.k = k
        self.reservoir: list[tuple[float, T]] = []  # (score, item)
        self.n_seen = 0
        self.rng = rng or random.Random()

    def push(self, score: float, item: T) -> None:
        self.n_seen += 1
        if len(self.reservoir) < self.k:
            heapq.heappush(self.reservoir, (score, item))
        elif score > self.reservoir[0][0]:
            heapq.heapreplace(self.reservoir, (score, item))

    def items(self) -> list[tuple[float, T]]:
        """Return reservoir contents sorted by score descending."""
        return sorted(self.reservoir, key=lambda x: -x[0])


class TopKTracker[T]:
    """Track the top-k items by score using a bounded min-heap. O(n log k)."""

    def __init__(self, k: int):
        self.k = k
        self.heap: list[tuple[float, int, T]] = []  # (score, tiebreak, item)
        self._counter = 0

    def push(self, score: float, item: T) -> None:
        self._counter += 1
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, (score, self._counter, item))
        elif score > self.heap[0][0]:
            heapq.heapreplace(self.heap, (score, self._counter, item))

    def items(self) -> list[tuple[float, T]]:
        return sorted([(s, item) for s, _, item in self.heap], key=lambda x: -x[0])


def run_simulation(
    n_games: int = 1_000_000,
    n_dice: int = 10,
    top_k: int = 10,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)

    # Track luckiest (fewest rolls) and unluckiest (most rolls) games.
    luckiest = TopKTracker[int](top_k)
    unluckiest = TopKTracker[int](top_k)

    # Reservoir sample: uniform random sample of game lengths.
    reservoir = ReservoirSampler[tuple[int, int]](k=100, rng=rng)

    total_rolls = 0
    min_rolls = n_dice + 1
    max_rolls = 0

    t0 = time.monotonic()
    for game_id in range(n_games):
        rolls = tenzi_game(n_dice, rng)
        total_rolls += rolls
        min_rolls = min(min_rolls, rolls)
        max_rolls = max(max_rolls, rolls)

        # For "luckiest", we want lowest roll count. Negate for max-heap.
        luckiest.push(-rolls, game_id)
        unluckiest.push(rolls, game_id)

        # Reservoir sampling with roll count as score.
        reservoir.push(rng.random(), (game_id, rolls))

        if (game_id + 1) % 200_000 == 0:
            elapsed = time.monotonic() - t0
            rate = (game_id + 1) / elapsed
            print(f"  {game_id + 1:>10,d} games  ({rate:,.0f} games/sec)")

    elapsed = time.monotonic() - t0
    avg_rolls = total_rolls / n_games

    print(f"\n=== Tenzi Monte Carlo ({n_games:,d} games, {n_dice} dice) ===")
    print(f"  time:      {elapsed:.2f}s ({n_games / elapsed:,.0f} games/sec)")
    print(f"  avg rolls: {avg_rolls:.3f}")
    print(f"  min rolls: {min_rolls}")
    print(f"  max rolls: {max_rolls}")

    print(f"\n=== Top-{top_k} luckiest games (fewest rolls) ===")
    for neg_score, game_id in luckiest.items():
        print(f"  game {game_id:>8,d}: {-neg_score:.0f} rolls")

    print(f"\n=== Top-{top_k} unluckiest games (most rolls) ===")
    for score, game_id in unluckiest.items():
        print(f"  game {game_id:>8,d}: {score:.0f} rolls")

    print("\n=== Reservoir sample (10 of 100 uniformly sampled games) ===")
    sample = reservoir.items()[:10]
    for _, (game_id, rolls) in sample:
        print(f"  game {game_id:>8,d}: {rolls} rolls")


def main() -> None:
    n_games = 1_000_000
    if "--fast" in sys.argv:
        n_games = 100_000

    run_simulation(n_games=n_games)


if __name__ == "__main__":
    main()

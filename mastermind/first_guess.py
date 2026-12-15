"""Test a fixed refinement of minimax on fresh simulated Fallout screens.

Compare largest reply groups in descending order. This uses the second-largest
only when the largest tie, and so on. Screen order breaks a remaining tie.
The pilot tried this, squared-size ties, and two capped-count lookahead rules on
300 short-word screens (seed 791). Freeze the lexicographic rule before the
fresh comparison, which uses seed 20261215 and 1,000 screens per level.
"""

import json
import random
from collections import Counter
from pathlib import Path

from mastermind import fallout3 as fo

RESULTS = Path(__file__).parent / "results" / "first-guess.json"


def balanced_parts(table: fo.Table, candidates: list[int]) -> int:
    """Minimize reply group sizes in descending order, then prefer a candidate."""
    return min(
        range(len(table)),
        key=lambda g: (
            sorted((len(p) for p in fo.partition(table, g, candidates).values()), reverse=True),
            g not in candidates,
            g,
        ),
    )


def compare(screens: int = 1000, seed: int = 20261215) -> dict:
    """Score both first guesses, then allow optimal play for all later guesses."""
    pool = fo.words_by_length()
    rows = {}
    all_shares = [[], []]
    all_gains = []
    examples = {}
    for level, lengths in fo.LEVELS.items():
        n = fo.COUNTS[level][-1]
        rng = random.Random(f"{seed} {level} {n}")
        shares = [[], []]
        gains = []
        outcomes = Counter()
        histogram = Counter()
        for _ in range(screens):
            screen = rng.sample(pool[rng.choice(lengths)], n)
            table = fo.likeness_table(screen)
            candidates = list(range(n))
            guesses = [fo.minimax(table, candidates), balanced_parts(table, candidates)]
            values = fo.most_cracked(table)
            top = max(values)
            histogram[values[guesses[0]], values[guesses[1]], top] += 1
            for arm, guess in enumerate(guesses):
                shares[arm].append(values[guess] / top)
            gain = (values[guesses[1]] - values[guesses[0]]) / n
            gains.append(gain)
            name = "win" if gain > 0 else "loss" if gain < 0 else "tie"
            outcomes[name] += 1
            if name != "tie" and name not in examples:
                examples[name] = {"screen": screen, "guesses": guesses, "values": values}
        for arm in (0, 1):
            all_shares[arm].extend(shares[arm])
        all_gains.extend(gains)
        rows[level] = {
            "words": n,
            "outcomes": dict(outcomes),
            "counts": [[*scores, count] for scores, count in sorted(histogram.items())],
            "share_of_optimum": [fo.mean_interval(s) for s in shares],
            "paired_success_gain": fo.mean_interval(gains),
        }
    return {
        "seed": seed,
        "screens_per_level": screens,
        "dictionary_sha256": fo.ENABLE_SHA256,
        "levels": rows,
        "overall_share_of_optimum": [fo.mean_interval(s) for s in all_shares],
        "overall_paired_success_gain": fo.mean_interval(all_gains),
        "examples": examples,
    }


if __name__ == "__main__":
    RESULTS.write_text(json.dumps(compare(), indent=2) + "\n")
    print(RESULTS)

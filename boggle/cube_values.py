"""Paired comparisons of the cost of blanking a cube on the notebook's seeded boards.

Run ``python -m boggle.cube_values`` to regenerate results/cube-values.json.
The normal intervals use Bonferroni over every pair, including pairs selected
by sorting the sample means. Their family coverage is asymptotic, not exact.
"""

import json
from itertools import combinations
from math import comb, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from boggle.board import CUBES, all_cube_losses, load_words, make_trie, sample_layouts

HERE = Path(__file__).parent
SEED = 20161126
BOARDS = 15000


def comparisons(losses, alpha=0.05):
    """All paired mean differences and simultaneous bounds on descending mean ranks."""
    x = np.asarray(losses, dtype=float)
    if x.ndim != 2 or min(x.shape) < 2 or not 0 < alpha < 1:
        raise ValueError("need at least two boards, two cubes and 0 < alpha < 1")
    n, k = x.shape
    z = NormalDist().inv_cdf(1 - alpha / (2 * comb(k, 2)))
    rank_low, rank_high = [1] * k, [k] * k
    pairs = []
    resolved = 0
    for i, j in combinations(range(k), 2):
        difference = x[:, i] - x[:, j]
        mean = float(difference.mean())
        se = float(difference.std(ddof=1)) / sqrt(n)
        low, high = mean - z * se, mean + z * se
        resolved += low > 0 or high < 0
        if low > 0:
            rank_low[j] += 1
            rank_high[i] -= 1
        elif high < 0:
            rank_low[i] += 1
            rank_high[j] -= 1
        pairs.append(
            dict(
                cubes=[i, j],
                mean=mean,
                standard_error=se,
                interval=[low, high],
                first_higher=int((difference > 0).sum()),
                equal=int((difference == 0).sum()),
            )
        )
    return dict(
        boards=n,
        alpha=alpha,
        method="paired normal intervals, Bonferroni over all cube pairs",
        z=z,
        means=x.mean(axis=0).tolist(),
        ranks=[[a, b] for a, b in zip(rank_low, rank_high, strict=True)],
        resolved=resolved,
        pairs=pairs,
    )


def report(boards=BOARDS, seed=SEED):
    trie = make_trie(load_words(HERE / "enable1.txt"))
    losses = all_cube_losses(sample_layouts(boards, seed), trie, processes=4)
    return dict(seed=seed, cubes=CUBES, **comparisons(losses))


if __name__ == "__main__":
    (HERE / "results/cube-values.json").write_text(json.dumps(report(), indent=2) + "\n")

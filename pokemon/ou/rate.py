"""One number for each player, from every match at once.

python -m pokemon.ou.rate MATCHES.json [ANCHOR]

MATCHES.json is a list of [player, rival, score, low, high]: the player's share of the wins and its
95% interval, all from 0 to 1. ANCHOR is the player set to 1500; the first one is used otherwise.

Elo updates one match after another, so its numbers depend on the order and on a step size. Here all
matches are fitted together (Bradley and Terry, 1952). The numbers keep Elo's scale: 100 points more
means winning 64% of the battles, 200 points 76%.

One number cannot say that A beats B, B beats C and C beats A. `extra` measures how far matches stray
from the numbers beyond their own luck, in the same points. It widens every interval. When it is large,
read the table of matches rather than the numbers.
"""

import json
import sys
from math import comb, erf, sqrt
from pathlib import Path

import numpy as np

POINTS = 400 / np.log(10)


def expected(points: float) -> float:
    return 1 / (1 + np.exp(-points / POINTS))


def gaps(score, low, high):
    """Each match as a difference in points, and its standard error."""
    score = np.clip(score, 0.0005, 0.9995)
    slope = POINTS / (score * (1 - score))
    return POINTS * np.log(score / (1 - score)), np.maximum((high - low) / 3.92, 0.0005) * slope


def solve(sides, gap, error, extra):
    """Points, their covariance, and how well `extra` explains the matches (a restricted likelihood)."""
    weight = 1 / (error**2 + extra**2)
    about = sides.T @ (weight[:, None] * sides)
    cov = np.linalg.inv(about)
    points = cov @ (sides.T @ (weight * gap))
    miss = gap - sides @ points
    fit = np.log(weight).sum() - (weight * miss**2).sum() - np.linalg.slogdet(about)[1]
    return points, cov, fit / 2


def rate(matches: list, anchor: str | None = None):
    """The players, best first, their points, the covariance of these, and `extra`."""
    names = sorted({m[i] for m in matches for i in (0, 1)})
    anchor = anchor or matches[0][0]
    joined = {anchor}
    while more := {n for m in matches if joined & set(m[:2]) for n in m[:2]} - joined:
        joined |= more
    if lost := set(names) - joined:
        raise ValueError(f"No chain of matches links these to {anchor}: {sorted(lost)}")
    free = [n for n in names if n != anchor]
    sides = np.array([[(n == m[0]) - (n == m[1]) for n in free] for m in matches], float)
    gap, error = gaps(*np.array([m[2:5] for m in matches], float).T)
    # With no more matches than unknowns, nothing is left over to measure `extra` with.
    tries = np.arange(0, 201.0) if len(matches) > len(free) else [0.0]
    extra = float(max(tries, key=lambda x: solve(sides, gap, error, x)[2]))
    points, cov, _ = solve(sides, gap, error, extra)
    names, full = [*free, anchor], np.zeros((len(names), len(names)))
    full[:-1, :-1] = cov
    points = np.append(points, 0) + 1500
    order = np.argsort(-points, kind="stable")
    return [names[i] for i in order], points[order], full[np.ix_(order, order)], extra


def series(p: float, games: int = 99) -> float:
    """The chance of winning most of `games` battles."""
    return sum(
        comb(games, k) * p**k * (1 - p) ** (games - k) for k in range(games // 2 + 1, games + 1)
    )


def better(names, points, cov, a: str, b: str) -> tuple[float, float]:
    """The difference in points between two players and the chance that `a` is the better one."""
    i, j = names.index(a), names.index(b)
    gap = points[i] - points[j]
    error = sqrt(max(cov[i, i] + cov[j, j] - 2 * cov[i, j], 1e-9))
    return float(gap), 0.5 * (1 + erf(gap / error / sqrt(2)))


if __name__ == "__main__":
    matches = json.loads(Path(sys.argv[1]).read_text())
    anchor = sys.argv[2] if len(sys.argv) > 2 else matches[0][0]
    names, points, cov, extra = rate(matches, anchor)
    print(
        f"{'player':24} points   95% interval   best of 99 against {anchor}   chance it is better"
    )
    for i, name in enumerate(names):
        gap, sure = better(names, points, cov, name, anchor)
        half = 1.96 * sqrt(cov[i, i])
        spread = (
            f"{points[i] - half:5.0f} to {points[i] + half:4.0f}" if name != anchor else "fixed"
        )
        rest = f"{series(expected(gap)):6.0%} {sure:30.1%}" if name != anchor else ""
        print(f"{name:24} {points[i]:6.0f}   {spread:12}   {rest}")
    print(f"extra: {extra:.0f} points that one number per player does not explain")

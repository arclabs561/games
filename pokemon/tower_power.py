"""Plan paired Tower studies with shared opponent lists."""

from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from pokemon.overnight import atomic
from pokemon.p53_report import read

NORMAL = NormalDist()
Z = NORMAL.inv_cdf(0.975)


def components(matrix):
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("Need complete paired runs by lists")
    r, l_count = x.shape
    rows, cols = x.mean(1), x.mean(0)
    residual = x - rows[:, None] - cols + x.mean()
    noise = float((residual**2).sum() / ((r - 1) * (l_count - 1)))
    return np.array([rows.var(ddof=1) - noise / l_count, cols.var(ddof=1) - noise / r, noise])


def power(se, gain):
    if se <= 0:
        raise ValueError("Cannot plan with zero estimated variance")
    return NORMAL.cdf(gain / se - Z) + NORMAL.cdf(-gain / se - Z)


def design(v, runs, lists):
    a, b, c = v
    parts = [float(a / runs), float(b / lists), float(c / (runs * lists))]
    se = sqrt(sum(parts))
    return dict(
        runs=runs,
        lists=lists,
        requests=2 * runs * (12 * 4 * 4 + 4 * 6 + lists),
        variance=parts,
        se=se,
        half=power(se, 0.5),
        one=power(se, 1),
        mde80=se * (Z + NORMAL.inv_cdf(0.8)),
        mde90=se * (Z + NORMAL.inv_cdf(0.9)),
        above_one_at_one=NORMAL.cdf(0),
        above_one_at_two=NORMAL.cdf(1 / se),
    )


def cheapest(v, target=0.9):
    sizes = range(24, 513, 4)
    designs = (design(v, r, l_count) for r in sizes for l_count in sizes)
    return min(
        (d for d in designs if d["one"] >= target), key=lambda d: d["requests"], default=None
    )


def report(rows):
    if len(rows) != 28 or any(
        [r["arm"] for r in pair] != ["mean", "cases"]
        or any(r["seed"] != i or len(r["test"]) != 24 for r in pair)
        for i, pair in enumerate(rows)
    ):
        raise ValueError("P79 pairs")
    x = np.array([np.subtract(b["test"], a["test"]) for a, b in rows])
    raw = components(x)
    v = raw.clip(min=0)
    rng = np.random.default_rng(790)
    draws = [
        components(x[np.ix_(rng.integers(28, size=28), rng.integers(24, size=24))])
        for _ in range(5000)
    ]
    upper = np.maximum(v, np.quantile(draws, 0.95, axis=0))
    best = cheapest(v)
    return dict(
        raw=raw.tolist(),
        upper=upper.tolist(),
        panels=[design(v, *size) for size in [(28, 24), (56, 24), (28, 48), (28, 200)]],
        nominal=best,
        nominal80=cheapest(v, 0.8),
        inflated=cheapest(1.5 * v),
        stress=cheapest(upper),
        stressed_nominal=design(upper, best["runs"], best["lists"]) if best else None,
    )


if __name__ == "__main__":
    root = Path(__file__).parent / "results"
    atomic(root / "p79-power.json", report(read(root / "p79.json")["rows"]))

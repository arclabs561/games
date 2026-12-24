"""Exact regret of two ways to test three of six orders on a recorded route."""

from itertools import combinations, product
from math import comb

import numpy as np

from pokemon.overnight import HERE, atomic, revision
from pokemon.p83 import archived_blocks
from pokemon.scale_audit import verify

SUBSETS = {
    "random": list(combinations(range(6), 3)),
    "leads": list(product((0, 1), (2, 3), (4, 5))),
}


def count(scores):
    y = np.asarray(scores, dtype=np.int64)
    verify(
        y.ndim == 2 and y.shape[1] == 6 and len(y) > 0 and y.min() >= 0 and y.max() <= 70,
        "Order matrix",
    )
    best = y.max(axis=1)
    failures = y[:, :, None] < np.arange(1, int(best.max()) + 1)
    possible = np.arange(1, int(best.max()) + 1) <= best[:, None]
    ways = np.array([comb(i, 3) for i in range(7)])
    missed = {
        "random": ways[failures.sum(axis=1)],
        "leads": np.prod(failures.reshape(len(y), 3, 2, possible.shape[1]).sum(axis=2), axis=1),
    }
    result: dict = dict(n=len(y), best=int(best.sum()), eligible=int((best >= 7).sum()))
    for name, sets in SUBSETS.items():
        tried = y[:, sets].max(axis=2)
        loss = best[:, None] - tried
        misses = missed[name] * possible
        verify(np.array_equal(loss.sum(axis=1), misses.sum(axis=1)), "Threshold recount")
        verify(
            np.array_equal(
                (loss > 0).sum(axis=1),
                np.take_along_axis(
                    np.column_stack([np.zeros(len(y), dtype=int), misses]), best[:, None], axis=1
                ).ravel(),
            ),
            "Best miss",
        )
        result[name] = dict(
            shortfall=int(loss.sum()),
            miss=int((loss > 0).sum()),
            seven=int(((tried < 7) & (best[:, None] >= 7)).sum()),
        )
    return result


def analyze(blocks):
    counts = [count(v) for v in blocks]
    n = sum(r["n"] for r in counts)
    data = dict(
        trios=n,
        eligible=sum(r["eligible"] for r in counts),
        best=sum(r["best"] for r in counts) / n,
    )
    for method, subsets in SUBSETS.items():
        total = n * len(subsets)
        totals = {k: sum(r[method][k] for r in counts) for k in ("shortfall", "miss", "seven")}
        data[method] = dict(
            subsets=len(subsets),
            total=total,
            counts=totals,
            **{k: v / total for k, v in totals.items()},
        )
    gains = [(r["random"]["shortfall"] / 20 - r["leads"]["shortfall"] / 8) / r["n"] for r in counts]
    data.update(gains=gains, improved=sum(x > 0 for x in gains))
    return data


if __name__ == "__main__":
    atomic(
        HERE / "results/p85.json",
        dict(revision=revision(HERE), **analyze(v for _, v in archived_blocks())),
    )

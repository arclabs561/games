"""Partition the same covers into six groups. Run uv run python -m maps.sections."""

import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment

from maps import colors, data, som

OUT = Path(__file__).parent / "results" / "sections.json"
SIDE = 10
SHELVES = 6
CAPACITY = 24


def scatter(x: np.ndarray, labels: np.ndarray) -> float:
    """Sum squared distances from covers to their assigned means."""
    groups = [x[labels == i] for i in np.unique(labels)]
    return float(sum(((g - g.mean(0)) ** 2).sum() for g in groups))


def fill(cost: np.ndarray, capacity: int) -> np.ndarray:
    """An exact assignment at fixed centers. Empty slots can occur on any shelf."""
    n, k = cost.shape
    if n > capacity * k:
        raise ValueError("books do not fit")
    rows, slots = linear_sum_assignment(np.repeat(cost, capacity, axis=1))
    labels = np.empty(n, dtype=int)
    labels[rows] = slots // capacity
    return labels


def kmeans(x: np.ndarray, k: int, seed: int, capacity: int | None = None) -> np.ndarray:
    """Start with k sampled covers. Keep the previous center for an empty group."""
    centers = x[np.random.default_rng(seed).choice(len(x), k, replace=False)].copy()
    prev = None
    for _ in range(200):
        cost = ((x[:, None, :] - centers) ** 2).sum(2)
        labels = cost.argmin(1) if capacity is None else fill(cost, capacity)
        if prev is not None and np.array_equal(labels, prev):
            return labels
        for i in np.unique(labels):
            centers[i] = x[labels == i].mean(0)
        prev = labels
    raise ValueError("k-means did not converge")


def regions(model: som.SOM, k: int) -> np.ndarray:
    """Ward merges of learned grid colors restricted to groups sharing a grid edge."""
    n = len(model.grid)
    labels = np.arange(n)
    centers = model.weights.copy()
    size = np.ones(n)
    adjacent = colors.distances(model.grid) == 1
    for _ in range(n - k):
        left, right = np.where(np.triu(adjacent, 1))
        d2 = ((centers[left] - centers[right]) ** 2).sum(1)
        cost = d2 * size[left] * size[right] / (size[left] + size[right])
        best = cost.argmin()
        i, j = left[best], right[best]
        centers[i] = (size[i] * centers[i] + size[j] * centers[j]) / (size[i] + size[j])
        size[i] += size[j]
        labels[labels == j] = i
        adjacent[i, :] |= adjacent[j, :]
        adjacent[:, i] = adjacent[i, :]
        adjacent[j, :] = adjacent[:, j] = False
        adjacent[i, i] = False
    return np.unique(labels, return_inverse=True)[1]


def describe(x: np.ndarray, labels: np.ndarray, names: list[str]) -> dict:
    """Keep the books in each group, ordered by lightness for display."""
    d = colors.distances(x)
    np.fill_diagonal(d, np.inf)
    groups = [np.where(labels == i)[0] for i in range(SHELVES)]
    sizes = [len(g) for g in groups]
    return {
        "members": [[names[i] for i in g[np.argsort(x[g, 0], kind="stable")]] for g in groups],
        "sizes": sizes,
        "overflow": sum(max(n - CAPACITY, 0) for n in sizes),
        "kept": int((labels == labels[d.argmin(1)]).sum()),
        "scatter": round(scatter(x, labels), 6),
    }


def results() -> dict:
    names, palette = data.css_shelf()
    x = colors.oklab(palette)
    model = som.train(x, (SIDE, SIDE), 200 * len(x), seed=0, init="pca", snapshots=(0, 1000))
    cells = regions(model, SHELVES)
    positions = som.best_units(model, x)
    candidates = [kmeans(x, SHELVES, seed) for seed in range(20)]
    best = min(range(len(candidates)), key=lambda i: scatter(x, candidates[i]))
    limited = [kmeans(x, SHELVES, seed, CAPACITY) for seed in range(20)]
    best_limited = min(range(len(limited)), key=lambda i: scatter(x, limited[i]))
    complete = cut_tree(linkage(x, method="complete"), n_clusters=[SHELVES]).ravel()
    ward = cut_tree(linkage(x, method="ward"), n_clusters=[SHELVES]).ravel()
    # A square chooses its display swatch. A book chooses its filing location.
    # The two nearest-neighbor searches run in opposite directions.
    stages = []
    for step, weights in [*model.history.items(), (200 * len(x), model.weights)]:
        costs = ((weights[:, None, :] - x) ** 2).sum(2)
        paint = costs.argmin(1)
        stages.append(
            {
                "step": step,
                "palette": [palette[i] for i in paint],
                "cells": costs.argmin(0).tolist(),
            }
        )
    paint = ((model.weights[:, None, :] - x) ** 2).sum(2).argmin(1)
    luminance = (colors.srgb_to_linear(colors.hex_to_rgb(palette)) * [0.2126, 0.7152, 0.0722]).sum(
        1
    )
    return {
        "stages": stages,
        "grid": {
            "side": SIDE,
            "labels": cells.tolist(),
            "palette": [palette[i] for i in paint],
            "dark": (luminance[paint] < 0.179).tolist(),
            "cells": positions.tolist(),
            "occupancy": np.bincount(positions, minlength=SIDE**2).tolist(),
        },
        "som": describe(x, cells[positions], names),
        "kmeans": dict(seed=best, **describe(x, candidates[best], names)),
        "capacity": dict(seed=best_limited, **describe(x, limited[best_limited], names)),
        "ward": describe(x, ward, names),
        "complete": describe(x, complete, names),
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(results(), separators=(",", ":")) + "\n")

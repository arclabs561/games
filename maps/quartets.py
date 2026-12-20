"""Exhaust all four-color shelves: total-jump versus worst-jump objectives.

Run python -m maps.quartets. Every unordered quartet has equal weight; each
batch compares all twelve paths up to reversal using integer edge lengths.
"""

import json
import math
from itertools import combinations, islice, permutations
from pathlib import Path

import numpy as np

from maps import colors, data

OUT = Path(__file__).parent / "results" / "quartets.json"
SCALE = 1_000_000_000
PATHS = tuple(p for p in permutations(range(4)) if p[0] < p[-1])
LIMITS = (0, 25_000_000, 50_000_000, 100_000_000)
BIN_LABELS = ("zero", "(0,0.025]", "(0.025,0.05]", "(0.05,0.1]", ">0.1")


def scores(
    distances: np.ndarray, quartets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return min total, min worst (B), and min worst among total-minimizers (C)."""
    edges = {
        (a, b): distances[quartets[:, a], quartets[:, b]] for a, b in combinations(range(4), 2)
    }
    best_total = np.full(len(quartets), np.iinfo(np.int64).max, dtype=np.int64)
    best_worst = best_total.copy()
    total_worst = best_total.copy()
    for path in PATHS:
        steps = [edges[min(a, b), max(a, b)] for a, b in zip(path, path[1:], strict=False)]
        total = steps[0] + steps[1] + steps[2]
        worst = np.maximum(np.maximum(steps[0], steps[1]), steps[2])
        total_worst = np.where(
            total < best_total,
            worst,
            np.where(total == best_total, np.minimum(total_worst, worst), total_worst),
        )
        np.minimum(best_total, total, out=best_total)
        np.minimum(best_worst, worst, out=best_worst)
    return best_total, best_worst, total_worst


def enumerate_quartets(distances: np.ndarray, batch_size: int = 50_000) -> dict:
    """Stream combinations without retaining the palette's full quartet list."""
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    stream = combinations(range(len(distances)), 4)
    histogram = np.zeros(5, dtype=np.int64)
    maxima: dict[str, dict] = {"regret": {"units": -1}, "bottleneck": {"units": -1}}
    total_regret = 0
    count = 0
    while batch := list(islice(stream, batch_size)):
        quartets = np.asarray(batch, dtype=np.int64)
        _, bottleneck, total_worst = scores(distances, quartets)
        regret = total_worst - bottleneck
        histogram += np.bincount(np.searchsorted(LIMITS, regret, side="left"), minlength=5)
        count += len(batch)
        total_regret += int(regret.sum())
        for key, values in (("regret", regret), ("bottleneck", bottleneck)):
            at = int(np.argmax(values))
            value = int(values[at])
            hits = int((values == value).sum())
            if value > maxima[key]["units"]:
                maxima[key] = {"units": value, "indices": batch[at], "count": hits}
            elif value == maxima[key]["units"]:
                maxima[key]["count"] += hits
    if not count:
        raise ValueError("at least four colors are required")
    return {
        "quartets": count,
        "histogram": dict(zip(BIN_LABELS, histogram.tolist(), strict=True)),
        "regret_sum_units": total_regret,
        "maxima": maxima,
    }


def witness(indices, names, palette, distances) -> dict:
    """Choose by (sum,worst,path) or (worst,sum,path); report every step."""
    candidates = []
    for p in PATHS:
        order = tuple(indices[i] for i in p)
        steps = [int(distances[a, b]) for a, b in zip(order, order[1:], strict=False)]
        candidates.append((sum(steps), max(steps), order, steps))
    shortest = min(candidates, key=lambda row: row[:3])
    smoothest = min(candidates, key=lambda row: (row[1], row[0], row[2]))

    def record(row):
        total, worst, order, steps = row
        return {
            "order": [names[i] for i in order],
            "palette": [palette[i] for i in order],
            "steps_units": steps,
            "steps": [v / SCALE for v in steps],
            "total_units": total,
            "total": total / SCALE,
            "worst_units": worst,
            "worst": worst / SCALE,
        }

    return {
        "names": [names[i] for i in indices],
        "minimum_total": record(shortest),
        "minimum_bottleneck": record(smoothest),
        "regret_units": shortest[1] - smoothest[1],
        "regret": (shortest[1] - smoothest[1]) / SCALE,
    }


def results() -> dict:
    names, palette = data.css_shelf()
    distances = np.rint(colors.distances(colors.oklab(palette)) * SCALE).astype(np.int64)
    summary = enumerate_quartets(distances)
    assert summary["quartets"] == math.comb(len(names), 4)
    count = summary["quartets"]
    conflict = count - summary["histogram"]["zero"]
    return {
        "colors": len(names),
        "quartets": count,
        "paths_per_quartet": len(PATHS),
        "metric": "Euclidean Oklab, each distance rounded to the nearest 1e-9 (ties to even) before scoring.",
        "units_per_oklab": SCALE,
        "definitions": {
            "B": "Minimum worst jump over all paths.",
            "C": "Minimum worst jump among paths with minimum total jump.",
            "regret": "C minus B; conflict iff positive.",
            "weight": "Every unordered four-color set has equal weight.",
            "ties": "Total objective: minimize total then worst; bottleneck objective: minimize worst then total. Remaining ties use alphabetic path order up to reversal. Extreme quartets use the first alphabetically.",
        },
        "conflicts": conflict,
        "conflict_fraction": conflict / count,
        "regret_histogram": [
            {"bin": label, "count": n, "fraction": n / count}
            for label, n in summary["histogram"].items()
        ],
        "regret_sum_units": summary["regret_sum_units"],
        "mean_regret": summary["regret_sum_units"] / count / SCALE,
        "largest_regret": {
            "quartets_tied": summary["maxima"]["regret"]["count"],
            **witness(summary["maxima"]["regret"]["indices"], names, palette, distances),
        },
        "largest_bottleneck": {
            "quartets_tied": summary["maxima"]["bottleneck"]["count"],
            **witness(summary["maxima"]["bottleneck"]["indices"], names, palette, distances),
        },
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(results(), indent=2) + "\n")
    print(OUT)

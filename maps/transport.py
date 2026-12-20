"""Replay full-crop quartets with mass-conserving three-center transport.

Run python -m maps.transport. Enumerate every transportation-polytope basis;
integer sample counts make feasibility exact before dividing costs by 768.
"""

import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from maps import spines

OUT = Path(__file__).parent / "results" / "transport.json"


@lru_cache(maxsize=1)
def bases():
    """Return the 81 nonsingular five-edge bases of K3,3."""
    constraints = np.zeros((5, 9), dtype=np.int64)
    for i in range(3):
        constraints[i, 3 * i : 3 * i + 3] = 1
    for j in range(2):
        constraints[3 + j, j::3] = 1
    result = []
    for edges in combinations(range(9), 5):
        matrix = constraints[:, edges]
        if abs(np.linalg.det(matrix)) > 0.5:
            result.append((np.array(edges), np.rint(np.linalg.inv(matrix)).astype(np.int64)))
    assert len(result) == 81
    return result


def costs(centers, counts, pairs):
    """Minimum transport costs for pairs, with 768 integer samples per book."""
    if np.any(counts < 0) or np.any(counts.sum(axis=1) != 768):
        raise ValueError("each palette must have 768 nonnegative sample counts")
    left, right = pairs.T
    distances = np.sqrt(((centers[left, :, None] - centers[right, None, :]) ** 2).sum(-1))
    distances = distances.reshape(-1, 9)
    rhs = np.concatenate((counts[left], counts[right, :2]), axis=1)
    best = np.full(len(pairs), np.inf)
    for edges, inverse in bases():
        flow = rhs @ inverse.T
        feasible = (flow >= 0).all(axis=1)
        value = (flow * distances[:, edges]).sum(axis=1) / 768
        np.minimum(best, np.where(feasible, value, np.inf), out=best)
    return best


def result(draws=10_000, seed=18):
    saved = json.loads(spines.OUT.read_text())
    records = saved["books"]
    groups = spines.sample_groups(len(records), draws, seed)
    pairs = np.unique(
        np.concatenate([groups[:, [a, b]] for a, b in combinations(range(4), 2)]), axis=0
    )
    centers = np.array([r["centers"] for r in records])
    counts = np.array([r["counts"] for r in records], dtype=np.int64)
    matrices = {k: v for k, v in spines.distances(records).items() if k in ("mean", "palette")}
    matrix = np.zeros((len(records), len(records)))
    matrix[pairs[:, 0], pairs[:, 1]] = costs(centers, counts, pairs)
    matrix[pairs[:, 1], pairs[:, 0]] = matrix[pairs[:, 0], pairs[:, 1]]
    matrices["transport"] = matrix
    conflicts, changes, examples = spines.compare(
        records, groups, matrices, [("mean", "transport"), ("palette", "transport")]
    )
    return {
        "source": saved["source"],
        "scope": "Full crops only; stored three-center Oklab palettes and counts/768.",
        "method": "Minimum mass-conserving transport with Euclidean Oklab ground cost; enumerate all 81 spanning-tree bases of K3,3. Solve flows in integer counts, reject negative flows, minimize cost, divide by 768.",
        "rounding": saved["method"]["rounding"],
        "ties": saved["method"]["ties"],
        "intervals": saved["method"]["intervals"],
        "seed": seed,
        "draws": draws,
        "sampling": saved["analysis"]["sampling"],
        "unique_pairs": len(pairs),
        "conflicts": conflicts,
        "order_changes": changes,
        "examples": examples,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(result(), separators=(",", ":")) + "\n")
    print(OUT)

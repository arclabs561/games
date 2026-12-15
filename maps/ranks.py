"""How well a map keeps neighbors: trustworthiness, continuity, precision and recall.

Venna and Kaski ("Neighborhood preservation in nonlinear projection methods", ICANN 2001;
"Local multidimensional scaling", Neural Networks 19, 2006) define two scores for a
neighborhood of size k. A map is **trustworthy** if the points shown near a point are
near it in the data, and **continuous** if the points near it in the data are shown near
it. With r(i, j) the rank of j among i's neighbors in the data, U_k(i) the points among
i's k nearest on the map but not in the data, and V_k(i) the reverse,

    T(k) = 1 - 2 / (N k (2N - 3k - 1)) * sum_i sum_{j in U_k(i)} (r(i, j) - k),
    C(k) = the same with V_k(i) and the ranks on the map.

Both are 1 for a map that keeps every k-neighborhood. A map with ties (a shelf, where a
book has a neighbor on each side, or a self-organizing map, where several items share a
cell) is scored as Venna and Kaski did: the best and worst orders of the tied points are
both computed and averaged. When distances in the original data tie too, we average
each endpoint over all orders within each original tie. This extension prevents row
labels from deciding which equally near points count as neighbors.

Venna et al. ("Information retrieval perspective to nonlinear dimensionality reduction
for data visualization", JMLR 11, 2010) read the same two kinds of error as precision
(points retrieved from the map that are not true neighbors) and recall (true neighbors
not retrieved).
"""

from functools import cache
from math import comb

import numpy as np

from maps.colors import distances


def rank_matrix(dist: np.ndarray, tiebreak: np.ndarray | None = None) -> np.ndarray:
    """Ordinal ranks from 1 through n - 1, with self at rank 0.

    Ties in dist[i] are ordered by tiebreak[i] (smaller first), then by index.
    """
    n = len(dist)
    key2 = np.zeros_like(dist) if tiebreak is None else tiebreak
    ranks = np.empty((n, n), dtype=np.int64)
    idx = np.arange(n)
    for i in range(n):
        d = dist[i].copy()
        d[i] = -np.inf
        order = np.lexsort((idx, key2[i], d))
        ranks[i, order] = np.arange(n)
    return ranks


def _rank_bounds(
    dist: np.ndarray, tiebreak: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """First and last possible ordinal rank in each tied group, excluding self."""
    n = len(dist)
    lo, hi = np.empty((n, n), int), np.empty((n, n), int)
    for i in range(n):
        d = dist[i].copy()
        d[i] = -np.inf
        second = np.zeros(n) if tiebreak is None else tiebreak[i]
        order = np.lexsort((second, d))
        changes = np.r_[True, (np.diff(d[order]) != 0) | (np.diff(second[order]) != 0)]
        starts = np.flatnonzero(changes)
        sizes = np.diff(np.r_[starts, n])
        lo[i, order] = np.repeat(starts, sizes)
        hi[i, order] = np.repeat(starts + sizes - 1, sizes)
    return lo, hi


@cache
def _joint_tie_ranks(size: int, shared: int) -> tuple[tuple[int, int, float], ...]:
    """Joint rank offsets in a group of size members and a subgroup of shared members.

    For a chosen point at offset r, the shared - 1 other subgroup members occupy
    a uniform subset of size - 1 positions. Exactly s of them precede it with
    probability C(r,s) C(size-1-r,shared-1-s) / C(size-1,shared-1).
    """
    denominator = size * comb(size - 1, shared - 1)
    return tuple(
        (r, s, comb(r, s) * comb(size - 1 - r, shared - 1 - s) / denominator)
        for r in range(size)
        for s in range(max(0, shared - size + r), min(r, shared - 1) + 1)
    )


def _score(near_rank: np.ndarray, far_rank: np.ndarray, k: int) -> float:
    """1 - normalized sum of (far_rank - k) over pairs with far_rank > k >= near_rank."""
    n = len(near_rank)
    if not 1 <= k < n / 2:
        raise ValueError(f"k = {k} must be at least 1 and below N/2 = {n / 2}")
    mask = (near_rank <= k) & (near_rank > 0) & (far_rank > k)
    penalty = (far_rank[mask] - k).sum()
    return float(1 - 2 * penalty / (n * k * (2 * n - 3 * k - 1)))


def trust_continuity(
    data_dist: np.ndarray, map_dist: np.ndarray, ks: list[int]
) -> dict[str, list[float]]:
    """Average the map's best/worst tie scores over uniform original-data tie orders.

    Ties on the map are ordered by data rank: nearest-in-data first for the best case,
    last for the worst. Joint probabilities for tied ranks integrate the original orders
    analytically. Returns each endpoint's expectation and their midpoint. Endpoints
    bound map tie choices conditional on an original order, not all original orders.
    """
    lo, hi = _rank_bounds(data_dist)
    best, both_hi = _rank_bounds(map_dist, tiebreak=data_dist)
    worst, _ = _rank_bounds(map_dist, tiebreak=-data_dist)
    size, shared = hi - lo + 1, both_hi - best + 1
    n = len(lo)
    groups = [
        (a, b, (size == a) & (shared == b) & (lo > 0))
        for a, b in np.unique(np.column_stack((size.ravel(), shared.ravel())), axis=0)
    ]
    out: dict[str, list[float]] = {}
    for name, start in (("best", best), ("worst", worst)):
        out[f"trust_{name}"], out[f"cont_{name}"] = [], []
        for k in ks:
            if not 1 <= k < n / 2:
                raise ValueError(f"k = {k} must be at least 1 and below N/2 = {n / 2}")
            trust_penalty = cont_penalty = 0.0
            for a, b, mask in groups:
                data_start, map_start = lo[mask], start[mask]
                for r, s, probability in _joint_tie_ranks(int(a), int(b)):
                    rd = data_start + r
                    rm = map_start + (s if name == "best" else b - 1 - s)
                    trust_penalty += probability * np.maximum(rd[rm <= k] - k, 0).sum()
                    cont_penalty += probability * np.maximum(rm[rd <= k] - k, 0).sum()
            scale = 2 / (n * k * (2 * n - 3 * k - 1))
            out[f"trust_{name}"].append(float(1 - scale * trust_penalty))
            out[f"cont_{name}"].append(float(1 - scale * cont_penalty))
    for s in ("trust", "cont"):
        out[s] = [(a + b) / 2 for a, b in zip(out[f"{s}_best"], out[f"{s}_worst"], strict=True)]
    return out


def trustworthiness(x: np.ndarray, y: np.ndarray, k: int) -> float:
    """T(k) for data rows x shown at map rows y (the average over tie orders)."""
    return trust_continuity(distances(x), distances(y), [k])["trust"][0]


def continuity(x: np.ndarray, y: np.ndarray, k: int) -> float:
    """C(k) for data rows x shown at map rows y (the average over tie orders)."""
    return trust_continuity(distances(x), distances(y), [k])["cont"][0]


def line_distances(order: list[int]) -> np.ndarray:
    """Distances between books on a shelf: how many places apart they stand."""
    pos = np.empty(len(order))
    pos[order] = np.arange(len(order))
    return np.abs(pos[:, None] - pos[None, :])


def precision_recall(
    data_dist: np.ndarray, map_dist: np.ndarray, relevant: int, retrieved: list[int]
) -> tuple[list[float], list[float]]:
    """Mean precision and recall when the `relevant` nearest points in the data are the
    true neighbors and the k nearest on the map are retrieved, for each k (Venna et al.
    2010, section 2.1). Average uniformly and independently over tied data and map
    neighbors. With ties this expectation need not score an identical map as perfect."""
    lo, hi = _rank_bounds(data_dist)
    ml, mh = _rank_bounds(map_dist)
    true = np.clip((relevant - lo + 1) / (hi - lo + 1), 0, 1)
    np.fill_diagonal(true, 0)
    precision, recall = [], []
    for k in retrieved:
        got = np.clip((k - ml + 1) / (mh - ml + 1), 0, 1)
        np.fill_diagonal(got, 0)
        hits = (true * got).sum(axis=1)
        precision.append(float((hits / k).mean()))
        recall.append(float((hits / relevant).mean()))
    return precision, recall

"""Derive color summaries of public Seferehov spine crops for offline replay.

Regenerate: python -m maps.spines /path/to/seferehov
Without a folder, recompute quartet results from the committed summaries.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from maps import colors, quartets

OUT = Path(__file__).parent / "results" / "spines.json"
SHA = "b064030c99cd90df2f25adfa9a8c2c9f06342076"


def clusters(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Three deterministic means; nearest-to-mean then farthest-point initialization."""
    center = points.mean(axis=0)
    chosen = [int(np.argmin(((points - center) ** 2).sum(1)))]
    for _ in range(2):
        distance = ((points[:, None] - points[chosen]) ** 2).sum(2).min(1)
        chosen.append(int(np.argmax(distance)))
    centers = points[chosen].copy()
    previous = None
    for _ in range(100):
        assigned = ((points[:, None] - centers) ** 2).sum(2).argmin(1)
        if previous is not None and np.array_equal(assigned, previous):
            break
        previous = assigned
        for k in range(3):
            if np.any(assigned == k):
                centers[k] = points[assigned == k].mean(axis=0)
    else:
        raise ValueError("three-means did not converge in 100 iterations")
    counts = np.bincount(assigned, minlength=3)
    order = sorted(range(3), key=lambda k: (-int(counts[k]), *centers[k]))
    return centers[order], counts[order]


def sample_points(rgb: np.ndarray, central: bool = False) -> np.ndarray:
    """Read the same normalized grid from the full image or its central half."""
    height, width = rgb.shape[:2]
    nx, ny = (64, 12) if width >= height else (12, 64)
    fraction = 0.5 if central else 1
    xx = ((np.arange(nx) + 0.5) * width * fraction / nx + width * (1 - fraction) / 2).astype(int)
    yy = ((np.arange(ny) + 0.5) * height * fraction / ny + height * (1 - fraction) / 2).astype(int)
    samples = rgb[yy[:, None], xx].reshape(-1, 3) / 255
    return colors.lms_to_oklab(colors.apply(colors.SRGB_TO_LMS, colors.srgb_to_linear(samples)))


def extract(folder: Path, central: bool = False) -> list[dict]:
    records = []
    files = sorted([*folder.glob("test/*.webp"), *folder.glob("train/*.webp")])
    for path in files:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
            height, width = rgb.shape[:2]
            points = sample_points(rgb, central)
        centers, counts = clusters(points)
        records.append(
            {
                "id": path.relative_to(folder).as_posix(),
                "size": [width, height],
                "mean": np.round(points.mean(0), 9).tolist(),
                "centers": np.round(centers, 9).tolist(),
                "counts": counts.tolist(),
            }
        )
    if len(records) != 697:
        raise ValueError(f"expected 697 public crops, found {len(records)}")
    return records


def distances(records: list[dict]) -> dict[str, np.ndarray]:
    means = np.array([r["mean"] for r in records])
    centers = np.array([r["centers"] for r in records])
    weights = np.array([r["counts"] for r in records], float)
    weights /= weights.sum(1)[:, None]
    # d[i,j,a,b] is the Euclidean distance of cluster a in i to cluster b in j.
    d = np.sqrt(((centers[:, None, :, None] - centers[None, :, None, :]) ** 2).sum(-1))
    forward = (np.where(weights[None, :, None, :] > 0, d, np.inf).min(3) * weights[:, None, :]).sum(
        2
    )
    backward = (
        np.where(weights[:, None, :, None] > 0, d, np.inf).min(2) * weights[None, :, :]
    ).sum(2)
    return {
        "mean": colors.distances(means),
        "dominant": colors.distances(centers[:, 0]),
        "palette": (forward + backward) / 2,
    }


def interval(hits: int, trials: int) -> dict:
    """95% Wilson Monte Carlo interval conditional on the fixed collection."""
    z = 1.959963984540054
    p = hits / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    radius = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / denominator
    return {
        "count": hits,
        "trials": trials,
        "fraction": p,
        "wilson95": [float(center - radius), float(center + radius)],
    }


def sample_groups(n: int, draws: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([sorted(rng.choice(n, 4, replace=False).tolist()) for _ in range(draws)])


def compare(records, groups, distances_by_method, comparisons):
    """Compare complete sets of shortest paths, including ties, on the same draws."""
    draws = len(groups)
    matrices = {
        name: np.rint(matrix * quartets.SCALE).astype(np.int64)
        for name, matrix in distances_by_method.items()
    }
    masks = {}
    conflicts = {}
    for name, matrix in matrices.items():
        totals, best, total_worst = quartets.scores(matrix, groups)
        conflicts[name] = interval(int((total_worst > best).sum()), draws)
        mask = np.zeros(draws, dtype=np.int64)
        for bit, path in enumerate(quartets.PATHS):
            length = sum(
                matrix[groups[:, a], groups[:, b]] for a, b in zip(path, path[1:], strict=False)
            )
            mask |= (length == totals).astype(np.int64) << bit
        masks[name] = mask
    changes = {}
    examples = []

    def order_record(method, group):
        matrix = matrices[method]
        candidates = []
        for path in quartets.PATHS:
            order = [group[i] for i in path]
            steps = [int(matrix[a, b]) for a, b in zip(order, order[1:], strict=False)]
            candidates.append((sum(steps), max(steps), order, steps))
        total, worst, order, steps = min(candidates)
        return {
            "order": [records[i]["id"] for i in order],
            "steps": [v / quartets.SCALE for v in steps],
            "total": total / quartets.SCALE,
            "worst": worst / quartets.SCALE,
        }

    for a, b in comparisons:
        forced = (masks[a] & masks[b]) == 0
        changes[f"{a}_to_{b}"] = {
            "no_shared_shortest_order": interval(int(forced.sum()), draws),
            "different_optimal_sets": interval(int((masks[a] != masks[b]).sum()), draws),
        }
        if (a == "mean" or b == "transport") and np.any(forced):
            index = int(np.flatnonzero(forced)[0])
            group = groups[index]
            examples.append(
                {
                    "draw": index,
                    "ids": [records[i]["id"] for i in group],
                    "methods": {a: order_record(a, group), b: order_record(b, group)},
                }
            )
    return conflicts, changes, examples


def analyze(records: list[dict], draws: int = 10_000, seed: int = 18) -> dict:
    groups = sample_groups(len(records), draws, seed)
    matrices = distances(records)
    conflicts, changes, examples = compare(records, groups, matrices, combinations(matrices, 2))
    shift = np.array(
        [np.sqrt(((np.array(r["mean"]) - r["centers"][0]) ** 2).sum()) for r in records]
    )
    largest = sorted(range(len(records)), key=lambda i: (-shift[i], records[i]["id"]))[:12]
    return {
        "seed": seed,
        "draws": draws,
        "sampling": "Independent uniform unordered quartets; four distinct IDs within each draw, repeated quartets allowed across draws. Same draws for every representation.",
        "conflicts": conflicts,
        "order_changes": changes,
        "examples": examples,
        "largest_mean_dominant_shifts": [
            {"id": records[i]["id"], "distance": float(shift[i])} for i in largest
        ],
    }


def result(records: list[dict], central_records: list[dict]) -> dict:
    return {
        "source": {
            "dataset": "Seferehov public spine crops",
            "commit": SHA,
            "license": "CC BY 4.0",
            "credit": "Seferehov spines, Ami Heines",
            "url": "https://huggingface.co/datasets/amih/seferehov-spines",
            "splits": ["test", "train"],
        },
        "method": {
            "sampling": "64 by 12 stratified cell centers along long by short image axes; RGB converted to Oklab. No image resizing.",
            "clustering": "Three-means initialized with the sampled point closest to the mean, then twice the farthest point from existing centers. Distance ties use first sample or first cluster. Stop on unchanged assignments, at most 100 updates; retain an empty cluster center with zero weight. Sort by decreasing count then center coordinates.",
            "representations": "Mean Oklab; center of the largest cluster; or all three centers weighted by sample counts.",
            "palette_distance": "Half the sum of the two weighted nearest-center distances (symmetric Chamfer). This is a dissimilarity, without a metric claim.",
            "rounding": "Stored Oklab summaries rounded to 9 decimals; pair distances rounded to integer 1e-9 units before path scoring.",
            "ties": "Compare sets of all minimum-total paths up to reversal; a forced order change means no shared optimum. Example ties minimize worst jump then index order.",
            "intervals": "95% Wilson Monte Carlo intervals conditional on these 697 crops, not a population of bookcases.",
            "caveats": "Fixed grid can miss fine text or narrow stripes. Three-means approximates color mixtures and ignores spatial arrangement. Test and train crops may share physical books or photographic conditions; this is not a population sample.",
        },
        "books": records,
        "analysis": analyze(records),
        "central_half": {
            "crop": "Middle 50% of width and height (25% of image area), sampled at the same 64 by 12 normalized cell centers.",
            "books": central_records,
            "analysis": analyze(central_records),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    if args.folder:
        records, central_records = extract(args.folder), extract(args.folder, central=True)
    else:
        saved = json.loads(OUT.read_text())
        records, central_records = saved["books"], saved["central_half"]["books"]
    OUT.write_text(json.dumps(result(records, central_records), separators=(",", ":")) + "\n")
    print(OUT)

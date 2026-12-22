"""Summarize P11 population diversity across completed independent search seeds."""

import json
from pathlib import Path

import numpy as np

from pokemon.scale_coverage import digest
from pokemon.scale_tree import read_winners

ARMS = ("evolution", "control")
STRIDE = 2 * 97 * 3


def bands(values):
    """Pointwise seed quartiles; these describe spread, without confidence claims."""
    return dict(
        zip(
            ("q25", "median", "q75"),
            np.percentile(values, [25, 50, 75], axis=0).tolist(),
            strict=True,
        )
    )


def summarize(block, wins):
    """Summarize shape (seeds, 1000, 2, 97, 3) with matching race scores."""
    if block.ndim != 5 or block.shape[1:] != (1000, 2, 97, 3) or wins.shape != block.shape[:3]:
        raise ValueError("Expected complete paired seeds")
    if not len(block) or np.any(wins < 0) or np.any(wins > 233):
        raise ValueError("Invalid scores or empty sample")
    if np.any(np.diff(np.sort(block, axis=-1), axis=-1) == 0):
        raise ValueError("Repeated species within trio")
    sorted_trios = np.sort(block.astype(np.int64), axis=-1)
    encoded = sorted_trios[..., 0] * 65536 + sorted_trios[..., 1] * 256 + sorted_trios[..., 2]

    def distinct(start, stop):
        rows = np.sort(encoded[..., start:stop], axis=-1)
        return 1 + np.count_nonzero(np.diff(rows, axis=-1), axis=-1)

    entered, retained = distinct(0, 64), distinct(64, 96)
    output = {}
    for i, arm in enumerate(ARMS):
        collapse = []
        for series in retained[:, :, i]:
            unsettled = np.flatnonzero(series != 1)
            collapse.append(
                None
                if len(unsettled) and unsettled[-1] == 999
                else int(unsettled[-1] + 2)
                if len(unsettled)
                else 1
            )
        output[arm] = dict(
            entered=bands(entered[:, :, i]),
            retained=bands(retained[:, :, i]),
            wins=bands(wins[:, :, i]),
            persistent_collapse=collapse,
        )
    return dict(
        completed_seeds=len(block),
        generations=list(range(1, 1001)),
        arms=output,
        paired_difference=bands(wins[:, :, 0] - wins[:, :, 1]),
        method="At each generation, quartiles span completed search seeds. "
        "Entered counts distinct unordered species trios among 64 entries. Retained "
        "counts among 32 parents after retirement. Build and order differences do not "
        "create a new trio. Wins are cumulative champion selection wins out of 233. "
        "Paired differences subtract control from evolution within each seed before "
        "taking quartiles. Bands describe seed spread, not confidence intervals. "
        "Persistent collapse is the first generation with one retained trio at every "
        "remaining generation, even if that trio changes identity. Null means the "
        "final generation retained more than one trio.",
    )


def growth(base: Path, step: int):
    if type(step) is not int or not 1000 <= step <= 20000:
        raise ValueError("At least one completed seed required")
    base = Path(base)
    run = base / "scale-run"
    manifest = (run / "manifest.json").read_bytes()
    config = json.loads(manifest)["config"]
    width = (Path(__file__).parent / "results/width.json").read_bytes()
    if config["prefix"] != "P11" or config["source"]["results/width.json"] != digest(width):
        raise ValueError("Catalog mismatch")
    cache = base / "coverage" / ("retention-v1-" + digest(manifest) + ".bin")
    raw = cache.read_bytes()
    body = raw[64:]
    if raw[:64] != digest(body).encode() or len(body) % STRIDE or len(body) < step * STRIDE:
        raise ValueError("Invalid retention cache")
    end = step // 1000 * 1000
    block = np.frombuffer(body[: end * STRIDE], dtype=np.uint8).reshape(-1, 2, 97, 3)
    names = sorted(json.loads(width)["sets"])
    ids = {n: i for i, n in enumerate(names)}
    if np.any(block >= len(names)):
        raise ValueError("Unknown species")
    wins = np.zeros((end, 2), dtype=np.int64)
    for row in read_winners(run, end):
        index = (row["seed"] - 1) * 1000 + row["generation"] - 1
        arm = ARMS.index(row["arm"])
        if block[index, arm, 96].tolist() != [ids[g[0]] for g in row["champion"][:3]]:
            raise ValueError("Champion differs from retention cache")
        wins[index, arm] = row["wins"]
    return dict(
        step=step, **summarize(block.reshape(-1, 1000, 2, 97, 3), wins.reshape(-1, 1000, 2))
    )

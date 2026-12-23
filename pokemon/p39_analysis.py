"""Separate prediction margins, fit disagreement and battle randomness."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p38 import paired
from pokemon.p39 import changes
from pokemon.scale_audit import verify


def stability(lengths):
    x = np.asarray(lengths)
    n = x.shape[-1]
    ids = np.random.default_rng(0).integers(n, size=(10000, n))
    out = []
    for row in x:
        values = row[:, ids].mean(axis=-1)
        first = values == values.max(axis=0)
        shares = (first / first.sum(axis=0)).mean(axis=1)
        out.append(
            dict(
                shares=shares.tolist(),
                ties=int((first.sum(axis=0) > 1).sum()),
                mean=row.mean(axis=1).tolist(),
            )
        )
    return out


def analyze(d, pairs):
    verify(pairs.shape == (3022, 16, 2) and np.isin(pairs, [0, 1]).all(), "bad outcomes")
    i, j, old, new = np.asarray(changes(d)).T
    delta = pairs[:, :, 1] - pairs[:, :, 0]
    original = np.asarray(d["wins"])
    initial = original[i, new, 0, j] - original[i, old, 0, j]
    verify([(initial == v).sum() for v in (1, -1)] == [522, 374], "P38 transition drift")
    votes = (np.asarray(d["individualScout"]) == d["scout"]).sum(axis=0)
    p = np.asarray(d["known"])[:, :, 0, :]
    top = np.sort(p, axis=1)
    gap = top[:, -1] - top[:, -2]
    margin = p[i, new, j] - p[i, old, j]
    verify((margin >= 0).all(), "negative change")
    panel = np.zeros((64, 128))
    panel[i, j] = delta.mean(axis=1)
    primary = paired(panel, 4)
    primary["rolls"] = (delta.sum(axis=0) / panel.size).tolist()
    thresholds = []
    for t in (0, 0.02, 0.05, 0.10, 0.20):
        keep = margin >= t
        v = np.where(keep[:, None], delta, 0)
        thresholds.append(
            dict(
                threshold=t,
                changed=int(keep.sum()),
                gain=float(v.sum() / 16),
                difference=float(v.sum() / 16 / panel.size),
            )
        )

    def counts(x):
        return [int((x == v).sum()) for v in (-1, 0, 1)]

    transition = [counts(delta[initial == v]) for v in (-1, 0, 1)]
    groups = []
    for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 1.01)]:
        mask = (gap >= lo) & (gap < hi)
        use = mask[i, j]
        groups.append(
            dict(
                low=lo,
                total=int(mask.sum()),
                unanimous=int((votes[mask] == 5).sum()),
                swaps=int(use.sum()),
                gains=float(delta[use].sum() / 16),
            )
        )
    return dict(
        primary=primary,
        thresholds=thresholds,
        transition=transition,
        groups=groups,
        changedVotes=np.bincount(votes[i, j], minlength=6).tolist(),
        votes=np.bincount(votes.ravel(), minlength=6).tolist(),
        outcomes=counts(np.sign(delta.sum(axis=1))),
        twoWay=int(((delta.min(axis=1) < 0) & (delta.max(axis=1) > 0)).sum()),
        leads=stability(d["lengths"]),
        cases=[
            [int(a), int(b), int(votes[a, b]), int(x), *counts(row), *wins.tolist()]
            for a, b, x, row, wins in zip(i, j, initial, delta, pairs.sum(axis=1), strict=True)
        ],
    )


def audit(path):
    data = json.loads((HERE / "results/p38.json").read_bytes())
    manifest = json.loads((path / "manifest.json").read_bytes())
    completed = json.loads((path / "finished.json").read_bytes())
    verify(
        manifest["engine"] == data["engine"]
        and manifest["cases"] == [list(c) for c in changes(data)],
        "manifest mismatch",
    )
    pairs = np.full((3022, 16, 2), -1, dtype=int)
    caps = 0
    for file in path.glob("worker-*.gz"):
        with gzip.open(file) as f:
            for line in f:
                index, rows = json.loads(line)
                verify(
                    0 <= index < 3022 and (pairs[index] == -1).all() and len(rows) == 32,
                    "unexpected record",
                )
                for k, b in enumerate(rows):
                    verify(b["winner"] in ("p1", "p2", "") and b["commands"], "battle")
                    caps += int(b["capped"])
                    pairs[index, k // 2, k % 2] = int(b["winner"] == "p1" and not b["capped"])
    verify(pairs.size == completed["games"] and caps == completed["caps"], "budget")
    result = analyze(data, pairs)
    atomic(HERE / "results/p39.json", dict(completed, revision=manifest["revision"], **result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    audit(cli.parse_args().folder)

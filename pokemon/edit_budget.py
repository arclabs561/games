"""Retrospective P75 choice curves conditional on the recorded alternative sets."""

from itertools import combinations
from math import comb

import numpy as np

from pokemon.scale_audit import verify


def choices(selection, k):
    """Count decisions over equally likely subsets, always allowing the original."""
    n = len(selection) - 1
    wins = np.zeros(n + 1, dtype=int)
    for subset in combinations(range(1, n + 1), k):
        winner = max((0, *subset), key=selection.__getitem__)
        wins[winner] += 1
    verify(wins.sum() == comb(n, k), "Subset count")
    return wins


def curve(study):
    teams = study["finalists"]
    select = np.asarray([[sum(b["select"]) for b in t["builds"]] for t in teams])
    test = np.asarray([[b["test"] for b in t["builds"]] for t in teams])
    verify(select.shape == (27, 13) and test.shape == (27, 13, 24), "P75 panels")
    verify([t["winner"] for t in teams] == select.argmax(axis=1).tolist(), "Selection drift")
    bootstrap = np.random.default_rng(75).integers(0, 24, size=(10000, 24))
    records = []
    for k in range(13):
        weight = np.array([choices(v, k) for v in select]) / comb(12, k)
        delta = np.mean(np.einsum("ij,ijk->ik", weight, test) - test[:, 0], axis=0)
        interval = np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()
        records.append(
            dict(
                edits=k,
                subsets=comb(12, k),
                selection=float(np.mean(np.sum(weight * select, axis=1) - select[:, 0]) / 8),
                fresh=float(delta.mean()),
                interval=interval,
            )
        )
    verify(abs(records[-1]["fresh"] - study["summary"]["primary"]["mean"]) < 1e-10, "Full budget")
    return records

"""Recompute the Tower review's comparisons from its archived streak lengths."""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "results"
DATA = HERE / "tower-review"
DRAWS = 10_000


def load(name):
    return json.loads((DATA / name).read_bytes())


def ranks(x):
    """Ranks with ties averaged, since short means often tie."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends - counts + ends - 1) / 2)[inverse]


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def gap(new, old):
    """Mean paired gap with a 95% bootstrap interval, seed 0.

    One axis resamples schedules. Two axes resample teams and schedules.
    """
    d = np.asarray(new, float) - np.asarray(old, float)
    rng = np.random.default_rng(0)
    draws = [d[np.ix_(*(rng.integers(0, n, n) for n in d.shape))].mean() for _ in range(DRAWS)]
    return dict(
        mean=round(float(d.mean()), 2),
        interval=[round(float(q), 2) for q in np.quantile(draws, [0.025, 0.975])],
    )


def mean(x):
    return round(float(np.mean(x)), 2)


def ivs(rechecks):
    arms = np.array(rechecks["level50_210_teams"]["lengths"], float)
    archived, redrawn, perfect = arms
    return dict(
        shape=list(arms.shape),
        means=[mean(a) for a in arms],
        perfect_minus_archived=gap(perfect, archived),
        redrawn_minus_archived=gap(redrawn, archived),
    )


def slaking(rechecks):
    lead, parent = np.array(rechecks["slaking_vs_p34_iv31"], float)
    return dict(
        schedules=len(lead),
        means=[mean(lead), mean(parent)],
        silver=[round(float((x >= 35).mean()), 3) for x in (lead, parent)],
        gold=[round(float((x >= 70).mean()), 3) for x in (lead, parent)],
        gap=gap(lead, parent),
    )


def genes(data):
    fresh = {
        i: np.array(x, float) for i, x in zip(data["tested"], data["fresh_lengths"], strict=True)
    }
    chosen = data["random_set"]
    truth = np.array([fresh[i].mean() for i in chosen])
    out = {}
    for n in ("1", "2", "4"):
        raw, shared = (np.array(data["estimates"][n][k])[chosen] for k in ("raw", "genes"))
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(DRAWS):
            k = rng.integers(0, len(chosen), len(chosen))
            draws.append(spearman(shared[k], truth[k]) - spearman(raw[k], truth[k]))
        row = dict(
            raw=round(spearman(raw, truth), 2),
            shared=round(spearman(shared, truth), 2),
            gain_interval=[round(float(q), 2) for q in np.quantile(draws, [0.025, 0.975])],
        )
        if f"raw-{n}" in data["top20"]:
            a, b = (
                np.array([fresh[i] for i in data["top20"][f"{k}-{n}"]]).mean(0)
                for k in ("raw", "genes")
            )
            row["top20"] = dict(raw=mean(a), shared=mean(b), gap=gap(b, a))
        out[n] = row
    return out


def lookup(data):
    base, belief, oracle = np.array(data["level50_210_teams"], float)
    out = {
        "level50": dict(
            means=[mean(x) for x in (base, belief, oracle)],
            lookup_minus_base=gap(belief, base),
            exact_minus_lookup=gap(oracle, belief),
        )
    }
    arms = np.array(data["level100"]["lengths"], float)
    for i, name in enumerate(data["level100"]["teams"]):
        base, belief, oracle = arms[:, i]
        out[name] = dict(
            means=[mean(x) for x in (base, belief, oracle)],
            lookup_minus_base=gap(belief, base),
            exact_minus_lookup=gap(oracle, belief),
        )
    return out


def report():
    rechecks = load("rechecks.json")
    return dict(
        ivs=ivs(rechecks),
        slaking=slaking(rechecks),
        shared_members=genes(load("gene-evidence.json")),
        set_lookup=lookup(load("set-list-player.json")),
    )


if __name__ == "__main__":
    (HERE / "tower-review.json").write_text(json.dumps(report(), indent=2) + "\n")

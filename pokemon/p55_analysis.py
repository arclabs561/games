"""Paired descriptive analysis of P55's frozen selection rules."""

from collections import Counter

import numpy as np

POINTS = {"W": 1, "L": 0, "D": 0.5, "C": 0.5}


def panel(value, opponents, repeats, arms=4):
    if (
        not isinstance(value, list)
        or len(value) != arms
        or any(not isinstance(a, list) or len(a) != opponents for a in value)
        or any(
            not isinstance(p, str) or len(p) != repeats or any(c not in POINTS for c in p)
            for a in value
            for p in a
        )
    ):
        raise ValueError("Invalid outcome panel")
    return np.array([[[POINTS[c] for c in p] for p in a] for a in value])


def picks(value):
    scores = panel(value, 24, 4).mean(axis=2)
    means = scores.mean(axis=1)
    tails = np.sort(scores, axis=1)[:, :6].mean(axis=1)
    return [
        min(range(4), key=lambda i: (-means[i], i)),
        min(range(4), key=lambda i: (-tails[i], -means[i], i)),
    ]


def summarize(rows):
    if (
        not isinstance(rows, list)
        or len(rows) != 64
        or any(not isinstance(r, dict) for r in rows)
        or [r.get("i") for r in rows] != list(range(64))
    ):
        raise ValueError("Expected 64 ordered independent searches")
    means = {key: [] for key in ("original", "rematch", "test")}
    rules = []
    ties = dict(mean=0, bottom=0)
    counts = Counter()
    changed = 0
    for row in rows:
        arrays = {
            key: panel(row.get(key), opponents, repeats)
            for key, opponents, repeats in (
                ("original", 6, 2),
                ("rematch", 6, 8),
                ("select", 24, 4),
                ("test", 32, 8),
            )
        }
        chosen = picks(row["select"])
        if row.get("picks") != chosen:
            raise ValueError("Selection differs from recorded outcomes")
        changed += chosen[0] != chosen[1]
        s = arrays["select"].mean(axis=2)
        average = s.mean(axis=1)
        tail = np.sort(s, axis=1)[:, :6].mean(axis=1)
        ties["mean"] += int(np.sum(average == average.max()) > 1)
        ties["bottom"] += int(np.sum(tail == tail.max()) > 1)
        for key in means:
            means[key].append(arrays[key].mean(axis=(1, 2)))
        for key in arrays:
            counts.update(c for arm in row[key] for p in arm for c in p)
        test = arrays["test"]
        rules.append(tail_scores(test, chosen))
    return dict(
        means={k: np.mean(v, axis=0).tolist() for k, v in means.items()},
        averages={k: float(np.mean(v)) for k, v in means.items()},
        changed=changed,
        ties=ties,
        counts={k: counts[k] for k in POINTS},
        **compare(rules, 55),
    )


def tail_scores(test, chosen):
    scores = test.mean(axis=2)
    tail = np.sort(scores, axis=1)[:, :8].mean(axis=1)
    cross = np.zeros(len(test))
    for first, second in ((slice(0, 4), slice(4, 8)), (slice(4, 8), slice(0, 4))):
        identifying = test[:, :, first].mean(axis=2)
        measuring = test[:, :, second].mean(axis=2)
        indices = np.argsort(identifying, axis=1, kind="stable")[:, :8]
        cross += np.take_along_axis(measuring, indices, axis=1).mean(axis=1) / 2
    return [[scores[i].mean(), tail[i], cross[i]] for i in chosen]


def compare(rules, study):
    values = np.array(rules)
    differences = values[:, 1] - values[:, 0]
    delta = differences[:, 1]
    draws = np.random.default_rng(study).integers(64, size=(10000, 64))
    interval = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist()
    flips = np.random.default_rng(study * 10).choice([-1, 1], size=(49999, 64))
    p = (1 + int(np.sum(np.abs(flips @ delta) >= abs(delta.sum())))) / 50000
    mean = float(delta.mean())
    overall = float(differences[:, 0].mean())
    return dict(
        rules=[
            dict(zip(("overall", "tail", "crossfit"), v, strict=True))
            for v in values.mean(axis=0).tolist()
        ],
        difference=dict(
            mean=mean,
            interval=interval,
            iqm=float(np.sort(delta)[16:48].mean()),
            p=p,
            overall=overall,
            crossfit=float(differences[:, 2].mean()),
        ),
        advance=bool(mean >= 0.05 and interval[0] > 0 and p < 0.05 and overall >= -0.01),
    )

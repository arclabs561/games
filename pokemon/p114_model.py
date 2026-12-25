"""Historical ridge utility and a differentiable categorical proposal sampler."""

import hashlib
import json
from pathlib import Path

import numpy as np


def tokens(team):
    return [
        f"{i}:{kind}:{value}"
        for i, mon in enumerate(team)
        for kind, values in (
            ("species", [mon["species"]]),
            ("item", [mon["item"]]),
            ("move", mon["moves"]),
        )
        for value in values
    ]


def matrix(teams, vocabulary):
    x = np.zeros((len(teams), len(vocabulary)))
    for i, team in enumerate(teams):
        for key in tokens(team):
            if key in vocabulary:
                x[i, vocabulary[key]] = 1
    return x


def fit(archive, published):
    data = Path(archive).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != json.loads(Path(published).read_bytes())["frozen"]:
        raise ValueError("Historical archive hash mismatch")
    teams, scores = [], []
    for row in json.loads(data):
        seen = set()
        for stage in row["rounds"]:
            for i in stage["ids"]:
                if i not in seen:
                    seen.add(i)
                    teams.append(row["candidates"][i]["team"])
                    scores.append(float(np.mean(stage["scores"][str(i)][:2])))
    vocabulary = {v: i for i, v in enumerate(sorted({v for t in teams for v in tokens(t)}))}
    x = matrix(teams, vocabulary)
    y = np.asarray(scores)
    center = float(y.mean())
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - center))
    return (
        vocabulary,
        weights,
        center,
        dict(
            archive_sha256=digest,
            examples=len(y),
            features=x.shape[1],
            ridge=1.0,
            training_rmse=float(np.sqrt(np.mean((x @ weights + center - y) ** 2))),
            labels="First two practice streaks at each candidate's first appearance; no final tests.",
            reuse="P101 historical practice reused for training; duplicates across arms retained.",
        ),
    )


def softmax(logits):
    values = np.exp(np.asarray(logits) - np.max(logits))
    return values / values.sum()


def relaxed(logits, utilities, noise, temperature=0.7):
    """Return sample utility and its pathwise derivative for fixed Gumbel noise."""
    if temperature <= 0:
        raise ValueError("Positive temperature required")
    y = softmax((np.asarray(logits) + noise) / temperature)
    value = float(y @ utilities)
    return value, y * (utilities - value) / temperature


def propose(utilities, seed, arm):
    rng = np.random.default_rng(seed)
    logits = np.zeros(len(utilities))
    if arm == "relaxed":
        u = np.asarray(utilities)
        u = (u - u.mean()) / max(float(u.std()), 1e-8)
        for _ in range(100):
            _, gradient = relaxed(logits, u, rng.gumbel(size=len(u)))
            logits += 0.15 * gradient
    elif arm != "uniform":
        raise ValueError("Unknown arm")
    probabilities = softmax(logits)
    return rng.choice(
        len(utilities), 4, replace=False, p=probabilities
    ).tolist(), probabilities.tolist()


def interval(deltas):
    values = np.asarray(deltas)
    if values.shape != (12, 5):
        raise ValueError("Expected twelve groups with five paired seeds")
    rng = np.random.default_rng(114)
    groups = rng.integers(12, size=(10000, 12))
    means = values.mean(axis=1)
    boot = means[groups].mean(axis=1)
    return dict(
        mean=float(means.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        groups=means.tolist(),
        sd=float(means.std(ddof=1)),
        mde=2.8 * float(means.std(ddof=1)) / 12**0.5,
        iqm=float(np.sort(means)[3:9].mean()),
        seed_sd=float(values.std(axis=1, ddof=1).mean()),
    )

"""Learn species lead preferences on separate trainer blocks, then test them."""

import argparse
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic, revision


def validate(ids, scores):
    ids, scores = np.asarray(ids), np.asarray(scores)
    if (
        ids.ndim != 2
        or ids.shape[1] != 3
        or scores.shape != (len(ids), 6)
        or not np.issubdtype(ids.dtype, np.integer)
        or not np.issubdtype(scores.dtype, np.integer)
        or (ids < 0).any()
        or (scores < 0).any()
        or (scores > 70).any()
        or any(len(set(row)) != 3 for row in ids)
    ):
        raise ValueError("Expected distinct species and six integer streaks")
    return ids.astype(np.int64), scores.astype(np.int64)


def train(blocks):
    totals, counts = {}, {}
    for ids, scores in blocks:
        ids, scores = validate(ids, scores)
        leads = scores.reshape(-1, 3, 2).sum(axis=2)
        # Six times the centered lead mean, exactly integral.
        centered = 3 * leads - leads.sum(axis=1)[:, None]
        for row, values in zip(ids, centered, strict=True):
            for species, value in zip(row, values, strict=True):
                key = int(species)
                totals[key] = totals.get(key, 0) + int(value)
                counts[key] = counts.get(key, 0) + 1
    return {k: Fraction(v, 6 * counts[k]) for k, v in totals.items()}


def evaluate(rule, ids, scores):
    ids, scores = validate(ids, scores)
    leads = scores.reshape(-1, 3, 2).sum(axis=2)
    sevens = (scores >= 7).reshape(-1, 3, 2).sum(axis=2)
    gains, flips, selected = [], [], []
    above = below = equal = ties = 0
    for row, values, hits in zip(ids, leads, sevens, strict=True):
        predictions = [rule.get(int(k), Fraction(0)) for k in row]
        best = max(predictions)
        picks = [j for j, value in enumerate(predictions) if value == best]
        ties += len(picks) > 1
        actual = Fraction(sum(int(values[j]) for j in picks), 2 * len(picks))
        gain = actual - Fraction(int(values.sum()), 6)
        changed = Fraction(sum(int(hits[j]) for j in picks), 2 * len(picks)) - Fraction(
            int(hits.sum()), 6
        )
        above += gain > 0
        below += gain < 0
        equal += gain == 0
        gains.append(float(gain))
        flips.append(float(changed))
        selected.append(float(actual))
    return dict(
        n=len(ids),
        gain=sum(gains),
        seven=sum(flips),
        selected=sum(selected),
        baseline=float(scores.sum()) / 6,
        hindsight=float(leads.max(axis=1).sum()) / 2,
        above=above,
        below=below,
        equal=equal,
        ties=ties,
    )


def analyze(blocks):
    if len(blocks) != 64:
        raise ValueError("Exactly 64 complete blocks required")
    rules = [train(blocks[k:40:5]) for k in range(5)]
    rows = [[evaluate(rule, *block) for block in blocks[40:]] for rule in rules]
    sizes = np.array([r["n"] for r in rows[0]])
    if (sizes == 0).any():
        raise ValueError("Empty test block")
    gains = np.array([[r["gain"] for r in rs] for rs in rows])
    total = int(sizes.sum())
    mean = float(gains.sum() / (5 * total))
    rng = np.random.default_rng(84)
    boot = np.empty(10000)
    for i in range(len(boot)):
        ri, bi = rng.integers(5, size=5), rng.integers(24, size=24)
        boot[i] = gains[np.ix_(ri, bi)].sum() / (5 * sizes[bi].sum())
    block_means = gains.mean(axis=0) / sizes

    def aggregate(key):
        return sum(r[key] for rs in rows for r in rs) / (5 * total)

    return dict(
        primary=dict(
            mean=mean,
            interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            middle=float(np.sort(block_means)[6:18].mean()),
        ),
        rule_gains=(gains.sum(axis=1) / total).tolist(),
        test_trios=total,
        rule_trio_evaluations=5 * total,
        test_blocks=24,
        training_blocks=40,
        selected_mean=aggregate("selected"),
        baseline_mean=aggregate("baseline"),
        hindsight_mean=aggregate("hindsight"),
        seven_gain=aggregate("seven"),
        improved_blocks=int((block_means > 0).sum()),
        counts={
            key: sum(r[key] for rs in rows for r in rs)
            for key in ("above", "below", "equal", "ties")
        },
        blocks=rows,
        rules=[
            {str(k): [v.numerator, v.denominator] for k, v in sorted(rule.items())}
            for rule in rules
        ],
    )


if __name__ == "__main__":
    from pokemon.p83 import sample_blocks

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    started = time.monotonic()
    blocks = list(sample_blocks(args.prior, args.out, 64))
    report = dict(revision=revision(HERE), seed=84, **analyze(blocks))
    if time.monotonic() - started > 300:
        raise TimeoutError("P84 analysis budget exceeded")
    atomic(HERE / "results/p84.json", report)

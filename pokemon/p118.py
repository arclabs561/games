"""Choose one IV edit at a time with optional evidence from earlier teams."""

import hashlib
import json
import random
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from pokemon.p113 import HERE, cube
from pokemon.stat_goals import STATS

ARMS = ("shared", "local", "greedy", "uniform")
STARTS = 32


def library(cases):
    counts = np.zeros((6, 3))
    for case in cases:
        outcomes = cube(case)
        for bit in range(6):
            low = [m for m in range(64) if not m & (1 << bit)]
            delta = outcomes[:, [m | (1 << bit) for m in low]] - outcomes[:, low]
            counts[bit] += [(delta == value).mean() for value in (1, 0, -1)]
    return counts.tolist()


def credit(counts, parent, child, before, after):
    bit = parent ^ child
    if bit.bit_count() != 1:
        raise ValueError("An edit must change one IV")
    sign = 1 if child > parent else -1
    for a, b in zip(before, after, strict=True):
        counts[bit.bit_length() - 1][1 - sign * (b - a)] += 0.5


def search(practice, prior, arm, tag):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    order = random.Random(tag + "-priority").sample(range(64), 64)
    rng = random.Random(tag + "-actions")
    counts = [
        [a + (0 if arm == "local" else b) for a, b in zip((0.5, 2.0, 0.5), row, strict=True)]
        for row in prior
    ]
    initial = random.Random(tag + "-mask").randrange(64)
    seen = {initial: practice(initial)}
    path = []

    def rank(m):
        return -sum(seen[m]), order[m]

    for _ in range(7):
        for parent in sorted(seen, key=rank):
            options = [j for j in range(6) if (parent ^ (1 << j)) not in seen]
            if options:
                break
        else:
            raise ValueError("No untried neighbor")

        def value(j, parent=parent):
            weights = counts[j]
            if arm != "greedy":
                weights = [rng.gammavariate(x, 1.0) for x in weights]
            sign = -1 if parent & (1 << j) else 1
            return sign * (weights[0] - weights[2]) / sum(weights), -order[parent ^ (1 << j)]

        bit = rng.choice(options) if arm == "uniform" else max(options, key=value)
        child = parent ^ (1 << bit)
        seen[child] = practice(child)
        credit(counts, parent, child, seen[parent], seen[child])
        path.append([parent, child])
    return dict(
        start=initial,
        edges=path,
        practice=[sum(x) for x in seen.values()],
        selected=min(seen, key=rank),
    )


def replay(case, prior):
    raw = cube(case).astype(int).tolist()

    def practice(m):
        return raw[0][m], raw[1][m]

    trials = [
        {arm: search(practice, prior, arm, f"P118-{case['i']}-{i}") for arm in ARMS}
        for i in range(STARTS)
    ]
    for trial in trials:
        for path in trial.values():
            selected = path["selected"]
            path["test"] = [raw[2][selected], raw[3][selected]]
    scores = {arm: mean(mean(t[arm]["test"]) for t in trials) for arm in ARMS}
    return dict(case=case["i"], run=case["run"], scores=scores, trials=trials)


def contrast(rows, control):
    diffs = [r["scores"]["shared"] - r["scores"][control] for r in rows]
    rng = np.random.default_rng(118)
    samples = rng.choice(diffs, size=(10000, len(diffs))).mean(axis=1)
    sd = stdev(diffs)
    return dict(
        groups=diffs,
        mean=mean(diffs),
        sd=sd,
        mde_80=2.8 * sd / len(diffs) ** 0.5,
        interval=np.quantile(samples, [0.025, 0.975]).tolist(),
        ahead=sum(d > 0 for d in diffs),
        behind=sum(d < 0 for d in diffs),
        different=sum(
            t["shared"]["selected"] != t[control]["selected"] for r in rows for t in r["trials"]
        ),
    )


def build():
    path = HERE / "results/p106.json"
    src = json.loads(path.read_bytes())
    if tuple(src["stats"]) != tuple(STATS) or (src["low"], src["high"]) != (3, 31):
        raise ValueError("Invalid IV coding")
    train = [c for c in src["cases"] if c["run"] in (1, 2)]
    test = [c for c in src["cases"] if 3 <= c["run"] <= 8]
    if (len(train), len(test), len({c["i"] for c in src["cases"]})) != (20, 76, 96):
        raise ValueError("Wrong case partition")
    prior = library(train)
    rows = [replay(c, prior) for c in test]
    return dict(
        experiment="P118",
        status="complete",
        source={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                path,
                Path(__file__),
                HERE / "p113.py",
                HERE.parent / "experiments/plans/P118.md",
            )
        },
        training=[c["i"] for c in train],
        prior=prior,
        stats=src["stats"],
        starts=STARTS,
        n=len(rows),
        primary=contrast(rows, "local"),
        secondary={arm: contrast(rows, arm) for arm in ("uniform", "greedy")},
        arms={arm: mean(r["scores"][arm] for r in rows) for arm in ARMS},
        rows=rows,
    )


def article(d):
    p = d["primary"]
    n = d["n"]
    lo, hi = p["interval"]
    stats = "\n".join(
        f"| {name} | {gain:.3f} | {tie:.3f} | {loss:.3f} |"
        for name, (gain, tie, loss) in zip(d["stats"], d["prior"], strict=True)
    )
    scores = "\n".join(
        f"| {label} | {100 * d['arms'][arm]:.2f}% |"
        for arm, label in zip(
            ARMS, ("Shared sampling", "Local sampling", "Shared mean", "Uniform edit"), strict=True
        )
    )
    return f"""# P118. Should other teams influence the next IV edit?

Think of changing Speed on one Pokémon. Past battles can tell us how
often a higher Speed IV turned a loss into a win, how often it hurt and
how often it did nothing. Should we use those odds when deciding whether
to try Speed or a different stat on a new team?

Across {n} matchups, borrowing that history changed the chosen team's
win rate by {100 * p["mean"]:+.2f} percentage points versus starting from scratch
(95% interval {100 * lo:+.2f} to {100 * hi:+.2f}). The shared rule led in {p["ahead"]},
trailed in {p["behind"]} and tied in {n - p["ahead"] - p["behind"]}. It selected a different
IV vector in {p["different"]:,} of {n * d["starts"]:,} paired starts.

| How we chose the next stat | Win rate on reserved battle luck |
| --- | ---: |
{scores}

Each method tried eight IV vectors. We started from a random vector,
then changed one IV at a time between 3 and 31 on the strongest practice
candidate with an untried neighbor. We kept every candidate and tested
the best practice score on two unused rolls against the same trainer.
The other two Pokémon, moves, items, training and player stayed fixed.

## What the shared rule knew

The first two source runs supplied 20 matchups and 5,120 archived battles.
For each stat we compared high with low in 32 backgrounds and four rolls.
Each row totals 20 before rounding. A gain means the higher IV won where
the lower one failed. The evidence costs extra even though both methods
ask the same number of questions about a new matchup.

| IV | Gain | Same outcome | Loss |
| --- | ---: | ---: | ---: |
{stats}

Local Thompson sampling starts each stat with weights (0.5, 2, 0.5).
The shared rule adds the corresponding row. Each paired edit adds one
vote split across two rolls. For each available stat we draw probabilities
from a Dirichlet distribution with those weights. We choose the largest
sampled gain probability minus loss probability, reversing the sign for
a decrease. Shared mean always uses the weighted averages. Uniform ignores
the weights. Reversing a decrease lets the same counts inform both directions.

These are approximate weights. Edits reuse rolls, and a fast attacker may
benefit from Speed quite differently from a slow defender. We average
{d["starts"]} starts within each case before resampling {n} cases 10,000 times.
The approximate 80% detectable effect is {100 * p["mde_80"]:.2f} points. The interval
conditions on this particular library and roster. The replay reuses published
outcomes. It cannot establish benefits for new opponents, achievable IVs,
moves, items or Tower streaks.

See the [plan](../../experiments/plans/P118.md), [paths and scores](p118.json)
and [source experiment](p106.md). Run `python -m pokemon.p118`.
[Meta-Thompson sampling](https://proceedings.mlr.press/v139/kveton21a.html)
and [hierarchical bandits](https://proceedings.mlr.press/v151/hong22c.html)
motivate sharing. Here we freeze one prior for all evaluation cases.
"""


if __name__ == "__main__":
    data = build()
    (HERE / "results/p118.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    (HERE / "results/p118.md").write_text(article(data))
    print(data["primary"]["mean"], data["primary"]["interval"])

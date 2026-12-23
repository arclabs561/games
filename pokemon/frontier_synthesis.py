"""Post hoc comparisons across the P49 searches and the measured P48 matchup table."""

from fractions import Fraction

import numpy as np

from pokemon.frontier_examples import read
from pokemon.overnight import HERE, atomic


def aggregate(generations):
    # Within a search, retain all champions, seat swaps and policy variants.
    a = np.array([[r["scores"] for r in g["examples"]] for g in generations])
    if a.shape != (4, 64, 3, 4):
        raise ValueError("Incomplete search grid")
    draws = np.random.default_rng(4901).integers(64, size=(4, 10000, 64))

    def contrast(delta):
        samples = delta[np.arange(4)[:, None, None], draws].mean(axis=(0, 2))
        return dict(
            gain=float(delta.mean()),
            interval=np.quantile(samples, [0.025, 0.975]).tolist(),
            better=int((delta > 0).sum()),
            equal=int((delta == 0).sum()),
            worse=int((delta < 0).sum()),
        )

    return dict(
        scores=a.mean(axis=(0, 1)).tolist(),
        contrasts=dict(
            coevolution=contrast(a[:, :, 2, 0] - a[:, :, 1, 0]),
            training=contrast(a[:, :, 2, 0] - a[:, :, 0, 0]),
            player=contrast(a[:, :, 2, 1] - a[:, :, 2, 0]),
            challenger_player=contrast(a[:, :, 2, 2] - a[:, :, 2, 0]),
            joint=contrast(a[:, :, 2, 3] - a[:, :, 2, 0]),
        ),
    )


def vulnerability(game):
    # Include the half-point diagonal so all strategies face the same distribution.
    m = [[Fraction(v) for v in row] for row in game["matrix"]]
    avg = [sum(row) / len(m) for row in m]
    a, b, c = 2, 11, 12
    if avg[a] != max(avg) or not m[a][b] == m[b][c] == m[c][a] == 1:
        raise ValueError("Unexpected measured cycle")

    # q = (1-t) uniform + t all-C. Each competitor has a linear score in t.
    def crossing(j):
        d = avg[a] - avg[j]
        return d / (d + m[j][c] - m[a][c])

    t, j = min((crossing(j), j) for j in range(len(m)) if m[j][c] > m[a][c])
    mixed = [(x + y + z) / 3 for x, y, z in zip(m[a], m[b], m[c], strict=True)]
    return dict(
        first=j,
        threshold=str(t),
        share=str(t + (1 - t) / len(m)),
        worst=str(min(mixed)),
        counters=[i for i, x in enumerate(mixed) if x == min(mixed)],
        baseline=[float(x) for x in avg],
    )


def sensitivity(rows):
    stats = {}
    for kind in ("ivs", "move", "species"):
        groups = [r for study in rows for r in study["summary"] if r["kind"] == kind and r["n"]]
        stats[kind] = dict(
            slots=len(groups),
            **{key: sum(g[key] for g in groups) for key in ("n", "within_two", "rank_changes")},
        )
    return stats


def report():
    return dict(
        aggregate=aggregate(read("p49")["generations"]),
        vulnerability=vulnerability(read("p48")["generations"][2]),
        sensitivity=sensitivity(read("p51")["rows"]),
    )


if __name__ == "__main__":
    atomic(HERE / "results/frontier-synthesis.json", report())

"""Randomization p-values beside the intervals in the Tower review, P90, P91 and P92.

Teams and opponent lists both vary. A test over one axis treats the other as
fixed, so each comparison reports the larger p of the two. All are two-sided.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from pokemon.p91 import LISTS, SEEDS
from pokemon.p92_analysis import lengths

HERE = Path(__file__).parent / "results"
DRAWS = 100_000


def flips(differences):
    """Sign-flip p for a zero mean. Exact up to 16 values, else sampled."""
    d = np.asarray(differences, float)
    seen = abs(d.sum()) - 1e-9
    if len(d) <= 16:
        signs = np.array(list(itertools.product((-1, 1), repeat=len(d))))
        return float((abs(signs @ d) >= seen).mean())
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(DRAWS // 1000):
        signs = rng.integers(0, 2, (1000, len(d))) * 2 - 1
        hits += int((abs(signs @ d) >= seen).sum())
    return (hits + 1) / (DRAWS + 1)


def shuffles(new, old):
    """Label-shuffling p for equal means of two sets of teams."""
    a, b = np.asarray(new, float), np.asarray(old, float)
    x = np.concatenate([a, b])
    seen = abs(a.mean() - b.mean()) - 1e-9
    rng = np.random.default_rng(0)
    order = rng.permuted(np.tile(np.arange(len(x)), (DRAWS // 5, 1)), axis=1)
    y = x[order]
    gap = abs(y[:, : len(a)].mean(1) - y[:, len(a) :].mean(1))
    return (int((gap >= seen).sum()) + 1) / (len(order) + 1)


def holm(ps):
    out, last = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        last = min(1.0, max(last, (len(ps) - rank) * ps[i]))
        out[i] = last
    return out


def paired(new, old):
    d = np.asarray(new, float) - np.asarray(old, float)
    return dict(gap=round(float(d.mean()), 2), teams=flips(d.mean(1)), lists=flips(d.mean(0)))


def two_sets(new, old):
    a, b = np.asarray(new, float), np.asarray(old, float)
    return dict(
        gap=round(float(a.mean() - b.mean()), 2),
        teams=shuffles(a.mean(1), b.mean(1)),
        lists=flips(a.mean(0) - b.mean(0)),
    )


def above_half(raw):
    """Test that the rollout player removes exactly half of expected losses.

    Under that claim each battle's weighted (rollout loss - half usual loss)
    has mean zero, so its sign can be flipped.
    """
    wins = np.array([[int(c) for c in w] for w in raw["wins"]]).reshape(-1, LISTS * 70, SEEDS)
    d = []
    for j in range(0, len(raw["plays"]), 3):
        plays = raw["plays"][j : j + 3]
        p = plays[0]
        usual = 1 - wins[p["team"], p["battle"], SEEDS // 2 :].mean()
        d.append((1 - np.mean([q["win"] for q in plays]) - usual / 2) / p["chance"])
    return flips(d)


def report():
    def load(name):
        return json.loads((HERE / name).read_bytes())

    review = load("tower-review/rechecks.json")
    old, _, perfect = np.array(review["level50_210_teams"]["lengths"], float)
    slaking, parent = np.array(review["slaking_vs_p34_iv31"], float)
    lookup = load("tower-review/set-list-player.json")
    base, belief, _ = np.array(lookup["level50_210_teams"], float)
    sets = {k: [e["test"] for e in v] for k, v in load("p90.json")["sets"].items()}
    rows = {
        "IVs 31 minus archived": paired(perfect, old),
        "Slaking team minus P34": dict(
            gap=round(float((slaking - parent).mean()), 2), lists=flips(slaking - parent)
        ),
        "Set lookup minus usual": paired(belief, base),
        "P90 member scores minus finalists": two_sets(sets["model"], sets["finalists"]),
        "P91 share removed against one half": dict(battles=above_half(load("p91.json"))),
    }
    usual, public, revealed = lengths(load("p92.json"))
    rows["P92 public first turns minus usual"] = dict(
        gap=round(float((public - usual).mean()), 2), lists=flips((public - usual).mean(0))
    )
    ps = [max(v for k, v in r.items() if k != "gap") for r in rows.values()]
    for r, p, h in zip(rows.values(), ps, holm(ps), strict=True):
        r.update(p=p, holm=h)
    secondary = {
        "P90 member scores minus random partner": two_sets(sets["model"], sets["anchor"]),
        "P92 revealed minus public": dict(
            gap=round(float((revealed - public).mean()), 2),
            lists=flips((revealed - public).mean(0)),
        ),
    }
    return dict(primary=rows, secondary=secondary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "tower-pvalues.json")
    args = parser.parse_args()
    args.out.write_text(json.dumps(report(), indent=2) + "\n")

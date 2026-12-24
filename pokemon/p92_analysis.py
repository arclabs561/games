"""Compare whole streaks for the usual, public and revealed first turns in P92."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.p92 import ARMS, LISTS, SKIP

DRAWS = 10_000


def lengths(raw):
    out = np.full((len(ARMS), 2, LISTS), np.nan)
    for r in raw["rows"]:
        key = (ARMS.index(r["arm"]), r["team"], r["list"])
        if not 0 <= key[1] < 2 or not 0 <= key[2] < LISTS or not 0 <= r["length"] <= 70:
            raise ValueError("Invalid team, trainer list or streak")
        if not np.isnan(out[key]):
            raise ValueError("Repeated streak")
        out[key] = r["length"]
    if np.isnan(out).any():
        raise ValueError("Missing streak")
    return out


def gap(new, old):
    """Mean gap over both teams, resampling the lists they share."""
    d = (new - old).mean(0)
    rng = np.random.default_rng(92)
    draws = d[rng.integers(0, len(d), (DRAWS, len(d)))].mean(1)
    return dict(
        mean=round(float(d.mean()), 2),
        interval=[round(float(q), 2) for q in np.quantile(draws, [0.025, 0.975])],
        sd=round(float(d.std(ddof=1)), 2),
        by_team=[round(float(x), 2) for x in (new - old).mean(1)],
    )


def report(raw):
    x = lengths(raw)
    usual, public, revealed = x
    changes = {a: [c for r in raw["rows"] if r["arm"] == a for c in r["changes"]] for a in ARMS}
    planned = {
        a: sum(max(0, min(r["length"] + 1, 70) - SKIP) for r in raw["rows"] if r["arm"] == a)
        for a in ARMS
    }
    if not all(planned.values()):
        raise ValueError("No battles reached the planning stage")
    return dict(
        revision=raw["revision"],
        seconds=raw["seconds"],
        means={a: round(float(v.mean()), 2) for a, v in zip(ARMS, x, strict=True)},
        silver={a: int((v >= 35).sum()) for a, v in zip(ARMS, x, strict=True)},
        gold={a: int((v >= 70).sum()) for a, v in zip(ARMS, x, strict=True)},
        # Later loss per battle, counting only battles where the arms can differ.
        loss={
            a: round(float(((v >= SKIP) & (v < 70)).sum() / planned[a]), 4)
            for a, v in zip(ARMS, x, strict=True)
        },
        public_minus_usual=gap(public, usual),
        revealed_minus_public=gap(revealed, public),
        revealed_minus_usual=gap(revealed, usual),
        changed={a: round(len(changes[a]) / planned[a], 3) for a in ARMS[1:]},
        kinds={
            a: dict(
                Counter(
                    f"{c['usual'].split()[0]} to {c['chosen'].split()[0]}" for c in changes[a]
                ).most_common()
            )
            for a in ARMS[1:]
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(report(json.loads(args.raw.read_bytes())), indent=2) + "\n")

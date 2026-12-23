"""Exploratory comparisons of the already frozen P18 finalists. No new games."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from pokemon.p18 import ARMS, spread
from pokemon.scale_audit import verify

HERE = Path(__file__).parent


def contrast(a, b):
    delta = np.asarray(a, dtype=int) - np.asarray(b, dtype=int)
    return dict(
        **spread(delta),
        extra=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        same=int((delta == 0).sum()),
        games=delta.size,
    )


def recount(folder):
    data = json.loads((HERE / "results/p18.json").read_bytes())
    verify(json.loads((folder / "results.json").read_bytes()) == data, "Unrecognized results")
    observed = {}
    panel = None
    with gzip.open(folder / "races.jsonl.gz", "rt") as f:
        for line in f:
            batch = json.loads(line)
            if batch["label"][0] != "test":
                continue
            _, index = batch["label"]
            r = data["runs"][index]
            if panel is None:
                panel = batch["panel"]
            verify(panel == batch["panel"] and len(panel) == 256, "Panel mismatch")
            key = (r["arm"], r["seed"])
            verify(key not in observed, "Repeated run")
            observed[key] = {}
            for metric, j in [("base", 3), ("wins", ARMS.index(r["arm"]))]:
                team, program = batch["entries"][j]
                verify(
                    team == r["team"] and program == ([] if metric == "base" else r["program"]),
                    "Controller mismatch",
                )
                v = [game[0] for game in batch["rows"][j]]
                verify(len(v) == 256 and set(v) <= {0, 1} and sum(v) == r[metric], "Score mismatch")
                observed[key][metric] = v
    verify(len(observed) == 15, "Missing finalist")
    result = {}
    for metric in ("base", "wins"):
        counts = {a: [observed[a, s][metric] for s in range(1, 6)] for a in ARMS}
        result[metric] = {
            a + "-" + b: contrast(counts[a], counts[b])
            for a, b in [("simple", "random"), ("structured", "simple"), ("structured", "random")]
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(recount(p.parse_args().folder), indent=2))

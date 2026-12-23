"""Exploratory comparisons of the already frozen P18 finalists. No new games."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pokemon.p18 import ARMS, spread
from pokemon.p18_builds import Builds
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


def order_example(folder):
    """Follow the first front/back swap in the structured finalist's family."""
    trace = json.loads((HERE / "results/p18-flow.json").read_bytes())
    branch = next(r["lineage"] for r in trace if r["arm"] == "structured" and r["seed"] == 1)
    left, right = branch[:2]
    verify(right["op"] == "order" and left["program"] == right["program"], "No order swap")
    arms = [left["team"], right["team"]]
    matched = []
    with gzip.open(folder / "races.jsonl.gz", "rt") as f:
        for line in f:
            b = json.loads(line)
            label = b["label"]
            if label[:2] != [1, "structured"] or label[2] < right["gen"]:
                continue
            groups = defaultdict(dict)
            for (team, program), scores in zip(b["entries"], b["rows"], strict=True):
                names = [m["species"] for m in team]
                if names not in arms or program != right["program"]:
                    continue
                key = tuple(sorted(map(Builds.key, team)))
                groups[key][arms.index(names)] = scores
            for k, g in groups.items():
                if len(g) != 2:
                    continue
                matched.append(
                    (
                        k,
                        label[2],
                        label[3],
                        [
                            dict(
                                foes=[m["species"] for m in e["rival"]],
                                wins=[a[0], b2[0]],
                                caps=[a[2], b2[2]],
                            )
                            for e, a, b2 in zip(b["panel"], g[0], g[1], strict=True)
                        ],
                    )
                )
    verify(len({m[0] for m in matched}) == 1, "Ambiguous build identity")
    return dict(
        orders=arms,
        rounds=[dict(generation=g, round=j + 1, games=games) for _, g, j, games in matched],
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

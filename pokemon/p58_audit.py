"""Rebuild P58's generated teams and count coverage at different resolutions."""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p58 import MODES, pairs, summarize
from pokemon.scale_audit import verify
from pokemon.universal_net import REWARD


def audit(deps, folder):
    _, sim, compiled = verified_inputs(deps)
    data = read(folder / "p58.json")
    verify(
        data["compiled"] == compiled
        and all(digest(HERE / k) == v for k, v in data["files"].items()),
        "Source drift",
    )
    verify(digest(folder / "model-0-64.json") == data["model"], "Checkpoint")
    verify(summarize(data["rows"]) == data["summary"], "Results drift")
    test, train = Counter(), Counter()
    result = []
    with subprocess.Popen(
        ["node", str(HERE / "universal_worker.js"), str(sim)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        for i in range(5):
            for testing in (False, True):
                name = f"panels-{i}-{int(testing)}.json"
                verify(digest(folder / name) == data["panels"][name], "Panel digest")
                verify(
                    [pairs(proc, i, g, testing) for g in range(1, 5)] == read(folder / name),
                    "Independent redraw",
                )
        for g in range(1, 5):
            sets = {
                k: set()
                for k in (
                    "species",
                    "builds",
                    "ordered",
                    "unordered",
                    "opponents",
                    "build_trios",
                    "paired",
                )
            }
            for row in data["rows"]:
                trial = row["i"]
                saved = row["teams"][g - 1]
                bank = read(folder / f"panels-{trial}-1.json")[g - 1][::2]
                verify(
                    len(saved) == 256
                    and all(len({tuple(p[j]) for p in saved}) == 256 for j in range(2)),
                    "Panel",
                )
                for q, (t, u) in zip(bank, saved, strict=True):
                    verify(
                        [[m["species"] for m in q[k]] for k in ("team", "rival")] == [t, u],
                        "Draw mismatch",
                    )
                    builds = tuple(json.dumps(m, sort_keys=True) for m in q["team"])
                    sets["species"].update(t)
                    sets["builds"].update(builds)
                    sets["ordered"].add(tuple(t))
                    sets["unordered"].add(tuple(sorted(t)))
                    sets["opponents"].add(tuple(u))
                    sets["build_trios"].add(builds)
                    sets["paired"].add(tuple(t + u))
                scores = row["games"][g - 1]
                verify(
                    set(scores) == set(MODES) | ({"revised"} if g == 3 else set()), "Player list"
                )
                test.update("".join(scores.values()))
                verify(
                    len(row["training"]) == 64 and all(len(x) == 64 for x in row["training"]),
                    "Training budget",
                )
                for step in row["training"]:
                    train.update(step[16 * (g - 1) : 16 * g])
            result.append({k: len(v) for k, v in sets.items()})
    verify(
        sum(train.values()) == 20480
        and sum(test.values()) == 53760
        and (train.keys() | test.keys()) <= REWARD.keys(),
        "Game counts",
    )
    return dict(coverage=result, training=dict(train), test=dict(test))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", required=True, type=Path)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    atomic(args.out, audit(args.deps, args.folder))

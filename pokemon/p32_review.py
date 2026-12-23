"""Audit mutation records and compare finalists with learned neighbors."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p20 import streak
from pokemon.p32 import ARMS, edits, summarize
from pokemon.p33 import features
from pokemon.scale_audit import verify


def audit(folder):
    data = json.loads((folder / "results.json").read_bytes())
    rows = data["rows"]
    frozen = json.loads((folder / "frozen.json").read_bytes())
    verify(data["primary"] == summarize(rows), "paired test")
    games = 0
    for i, (r, before) in enumerate(zip(rows, frozen, strict=True)):
        verify(all(r[k] == v for k, v in before.items()), "unfrozen")
        if i < 60:
            name = f"{r['seed']}-{r['arm']}"
            verify(r["arm"] == ARMS[i % 3] and r["seed"] == i // 3 + 1, "identity")
            teams = json.loads((folder / f"teams-{name}.json").read_bytes())
            if i % 3 == 0:
                founders = teams[:4]
            verify(teams[:4] == founders and teams[r["winner"]] == r["team"], "founders")
            verify(r["seen"] == list(range(len(r["scores"]))), "missing")
            counts = [0, 0]
            with gzip.open(folder / f"{name}.jsonl.gz") as f:
                for line in f:
                    k, j, path = json.loads(line)
                    counts[int(j >= 2)] += len(path)
                    if j < 2 and k < len(r["scores"]):
                        if j == 0:
                            first = streak(path)
                        else:
                            verify(first + streak(path) == 2 * r["scores"][k], "score")
            verify(counts == [2400, 1200], "budget")
            games += sum(counts)
            for link in r["changes"]:
                k = link["child"]
                parent = link["parent"]
                changes = edits(teams[parent], teams[k])
                batch = r["batches"][k // 4 - 1]
                verify(
                    changes == link["changes"]
                    and len(changes) == batch["radii"][batch["choices"][k % 4]],
                    "edit mismatch",
                )
            if r["parent"]:
                verify(
                    rows[r["parentIndex"]]["team"]
                    == r["parent"]
                    == teams[r["changes"][r["winner"] - 4]["parent"]],
                    "parent",
                )
        with gzip.open(folder / f"test-{i}.gz") as f:
            records = [json.loads(line) for line in f]
        verify(len(records) == 48 and list(map(streak, records)) == r["lengths"], "test")
        games += sum(map(len, records))
    verify(games == data["games"], "count")
    return data


def gallery():
    data = json.loads((HERE / "results/p32.json").read_bytes())
    model = json.loads((HERE / "results/p33.json").read_bytes())
    projection = dict(zip(model["vocabulary"], np.array(model["projection"]), strict=True))

    def normalize(x):
        return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))

    def vector(t):
        return normalize(
            np.sum([v * projection[k] for k, v in features(t).items() if k in projection], axis=0)
        )

    members = model["builds"]
    teams = model["trios"]
    x = normalize(np.array([r["vector"] for r in teams]))
    y = normalize(np.array([r["vector"] for r in members]))
    lookup = []
    for r in data["rows"][:61]:
        t = r["team"]
        names = {m["species"] for m in t}
        sims = x @ vector(t)
        i = next(
            i for i in np.argsort(-sims) if names.isdisjoint(m["species"] for m in teams[i]["team"])
        )
        neighbors = []
        for m in t:
            s = y @ vector([m])
            j = next(j for j in np.argsort(-s) if members[j]["pokemon"]["species"] != m["species"])
            neighbors.append(dict(mon=members[j]["pokemon"], cosine=float(s[j])))
        lookup.append(dict(team=teams[i]["team"], cosine=float(sims[i]), members=neighbors))
    data.update(
        confirmation=json.loads((HERE / "results/p34.json").read_bytes()),
        matches=lookup,
        embedding={k: model[k] for k in ("errors", "species", "records", "families", "folds")},
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    atomic(HERE / "results/p32.json", audit(parser.parse_args().folder))

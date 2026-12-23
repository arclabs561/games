"""Recount choices and reproduce both P38 panels before publication."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p38 import orders, plan, summarize
from pokemon.scale_audit import verify


def recount(d):
    primary = d["primary"]
    before = after = changed = gained = lost = 0
    for g in range(64):
        for j in range(128):
            row = d["wins"][g]
            i = max(range(4), key=lambda k: d["prior"][g][k][0][j // 32])
            k = max(range(4), key=lambda k: d["known"][g][k][0][j])
            verify((i, k) == (d["blind"][g][j // 32], d["scout"][g][j]), "incorrect pick")
            x, z = row[i][0][j], row[k][0][j]
            before += x
            after += z
            changed += i != k
            gained += z > x
            lost += x > z
    verify(
        [before, after, changed, gained, lost]
        == [primary[k] for k in ("before", "after", "changed", "gained", "lost")],
        "bad contrast",
    )
    verify(gained - lost == after - before, "pairing")
    verify(all(d[k] == v for k, v in summarize(d).items()), "bad summary")


def audit(folder, fit, root, sim, out):
    d = json.loads((out / "results.json").read_bytes())
    frozen = json.loads((out / "frozen.json").read_bytes())
    verify(all(d[k] == v for k, v in frozen.items()), "changed decisions")
    with TemporaryDirectory() as tmp:
        replay, teams, fixed = plan(folder, fit, root, sim, Path(tmp))
    for k, v in replay.items():
        if k in ("forecast", "known", "prior"):
            np.testing.assert_allclose(v, d[k], atol=1e-10, rtol=0)
        else:
            verify(v == d[k], "replay " + k)
    verify(teams == [order for t in d["teams"] for order in orders(t)], "team order")
    records = caps = groups = 0
    with gzip.open(out / "races.jsonl.gz") as f:
        for i, line in enumerate(f):
            group = json.loads(line)
            verify(group["panel"] == d["foes"] and group["label"] == ["P38", i], "panel")
            verify(group["entries"] == [[t, None] for t in teams[12 * i : 12 * i + 12]], "build")
            outcomes = np.asarray(group["rows"], dtype=object)
            verify(outcomes.shape == (12, 128, 4), "battle count")
            verify(
                outcomes[:, :, 0].reshape(4, 3, 128).tolist() == d["wins"][i], "bad scouting record"
            )
            caps += int(outcomes[:, :, 2].sum())
            groups += 1
            records += 12 * 128
    verify(groups == 64 and caps == d["caps"][0], "scouting budget")
    target = out / "streak"
    tower = Tower(root, 100)
    with gzip.open(target / "panels.json.gz") as f:
        verify(
            json.load(f) == [ladder(tower, i, prefix="P38-streak") for i in range(32)],
            "streak opponents",
        )
    manifest = json.loads((target / "manifest.json").read_bytes())
    verify(fixed == [r["team"] for r in manifest["rows"]], "lead orders")
    seen = set()
    caps = 0
    for log in target.glob("worker-*.jsonl.gz"):
        with gzip.open(log) as f:
            for line in f:
                i, j, path = json.loads(line)
                verify(0 <= i < 192 and 0 <= j < 32 and (i, j) not in seen, "attempt")
                verify(streak(path) == d["lengths"][i // 3][i % 3][j], "streak")
                seen.add((i, j))
                caps += int(path[-1]["capped"])
                records += len(path)
    verify(len(seen) == 6144 and caps == d["caps"][1] and records == d["games"], "budget")
    recount(d)
    print(groups, len(seen), records)
    atomic(HERE / "results/p38.json", d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "fit", "root", "sim", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    audit(args.folder, args.fit, args.root, args.sim, args.out)

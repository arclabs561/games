"""Replay P11 evolutionary decisions using saved battle outcomes."""

import argparse
import io
import json
from collections import Counter
from pathlib import Path

from pokemon.ecology_run import Evolution
from pokemon.ecology_state import restore, snapshot
from pokemon.mating import PREFERENCES
from pokemon.race_store import Store
from pokemon.scale_run import ARMS, ArchiveBox, initial


def verify(ok, message):
    if not ok:
        raise ValueError(message)


class Replay(Evolution):
    def __init__(self, box, batches):
        self.box = box
        self.batches = iter(batches)
        self.prefix = "P11"
        self.state = {"history": []}
        self.siblings = {k: Counter() for k in PREFERENCES}
        self.journal = io.StringIO()
        self.log = io.StringIO()

    def show(self, t, wins, trials):
        pass

    def play(self, teams, opps, label, block=-1):
        batch = next(self.batches)
        verify(json.loads(json.dumps(teams)) == batch["teams"], "entrants or survivor order")
        verify(opps == batch["opponents"] and "P11-" + label == batch["label"], "panel")
        return [[b[0] for b in row] for row in batch["results"]]


def audit(run, root, steps):
    box = ArchiveBox(root, True)
    store = Store.__new__(Store)
    store.root = run / "checkpoints"
    result = []
    for step in steps:
        verify(1 <= step <= 20000, "selection step")
        state, payload = store.read(step)
        s, g = divmod(step - 1, 1000)
        if g == 0:
            pops = initial(box, "P11", s + 1)
        else:
            previous, _ = store.read(step - 1)
            pops = {a: restore(box, previous["pop"][a]) for a in ARMS}
        replay = Replay(box, payload["batches"])
        champions = []
        for arm in ARMS:
            eco, parents, history = pops[arm]
            keep = replay.race_pair(eco, parents, history, arm, s + 1, g + 1)
            champions.append(json.loads(json.dumps(keep[0])))
            if g != 999:
                verify(snapshot(eco, keep, history) == state["pop"][arm], "population state")
        verify(
            [json.loads(v) for v in replay.journal.getvalue().splitlines()] == payload["races"],
            "race journal",
        )
        verify(next(replay.batches, None) is None, "unused batch")
        if g == 999:
            verify(champions == state["frozen"][-1] and not state["pop"], "seed boundary")
        result.append(step)
    return dict(steps=result, arms=len(result) * 2, matched=True, new_battles=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "root"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument(
        "--steps", type=int, nargs="+", default=[1, 2, 9, 10, 100, 999, 1000, 1001, 1400]
    )
    args = p.parse_args()
    print(json.dumps(audit(args.run, args.root, args.steps)))

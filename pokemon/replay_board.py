"""Replay the P42 panel and publish only aggregate progress to a registered gallery."""

import argparse
import json
import threading
import time
from pathlib import Path

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_examples import read
from pokemon.frontier_setup import verified_inputs
from pokemon.gallery_login import STORE, atomic
from pokemon.replay_forks import run


def verify_game(row, base, opening, later):
    """Compare every matched branch to its original study, including multiplicity."""
    from collections import Counter

    def label(b, action):
        kind, slot = action.split()
        names = b["moves"] if kind == "move" else b["bench"]
        return kind + " " + names[int(slot) - 1]

    chosen, reply, win, *wins = opening["repeats"][0]
    if (
        base["commands"][0] != [chosen, reply]
        or later["win"] != win
        or int(base["winner"] == "p1" and not base["capped"]) != win
    ):
        raise ValueError("Baseline mismatch")
    first = {}
    others = Counter()
    for b in row["branches"]:
        at = b["at"]
        won = int(b["winner"] == "p1" and not b["capped"])
        if not at:
            first[b["choice"]] = won
        elif b["choice"] != base["commands"][at][0]:
            others[
                at,
                b["active"],
                b["turn"],
                b["forced"],
                label(b, base["commands"][at][0]),
                label(b, b["choice"]),
                won,
            ] += 1
    expected = Counter(
        (b["at"], b["active"], b["turn"], b["forced"], b["chosen"], b["alternative"], b["win"])
        for b in later["branches"]
    )
    if first != dict(zip(opening["choices"], wins, strict=True)) or others != expected:
        raise ValueError("Alternative outcome mismatch")


def monitor(deps, out, workers, store=STORE):
    if not (store / "source-path").is_file() or out.exists():
        raise ValueError("Requires a registered private gallery and a new run folder")
    root, _, _ = verified_inputs(deps)
    team = read("p42")["team"]
    openings = read("p44")["panels"]
    later = read("p45")["rows"]
    games = [
        dict(g, team=team, frontier=True)
        for k in range(5)
        for g in schedule(Streak(root), f"P42-test-{k}", 64)
    ]
    lock = threading.Lock()
    totals = dict(total=len(games), done=0, alternatives=0, rescues=0, risks=0)

    def publish(status):
        atomic(
            store / "replay-progress.json",
            json.dumps(dict(totals, status=status, updated=int(time.time()))).encode(),
        )

    def progress(row):
        win = row["winner"] == "p1" and not row["capped"]
        base = json.loads((out / row["base"]).read_bytes())
        k, i = divmod(row["index"], 64)
        verify_game(row, base, openings[k]["rows"][i], later[row["index"]])
        alternatives = [b for b in row["branches"] if b["choice"] != base["commands"][b["at"]][0]]
        changed = any((b["winner"] == "p1" and not b["capped"]) != win for b in alternatives)
        with lock:
            totals["done"] += 1
            totals["alternatives"] += len(alternatives)
            if changed:
                totals["risks" if win else "rescues"] += 1
            publish("running")

    publish("running")
    try:
        run(deps, games, out, workers, 600, progress=progress)
        if totals["done"] != len(games):
            raise ValueError("Missing replays")
    except BaseException:
        publish("stopped")
        raise
    publish("complete")
    print(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    monitor(args.deps, args.out, args.workers)

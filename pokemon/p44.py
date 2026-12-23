"""Re-evaluate all the legal openings in P42 with a common tactical continuation."""

import argparse
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_examples import read
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, dump, revision, seed
from pokemon.p41 import won
from pokemon.scale_audit import verify


def panel(root, sim, out, k, deadline):
    prior = read("p42")
    expected = prior["rows"][k]
    team = prior["team"]
    originals = schedule(Streak(root), f"P42-test-{k}", 64)
    games = []
    for i, game in enumerate(originals):
        for j in range(4):
            g = dict(game, team=team, frontier=True, trace=j == 0)
            if j:
                label = f"P44-{k}-{i}-{j}"
                g.update(seed=seed(label), aiSeed=random.Random(label + "-trainer").getrandbits(32))
            games.append(g)

    def batch(requests):
        if (out / "STOP").exists() or time.monotonic() >= deadline:
            raise TimeoutError
        result = subprocess.check_output(
            ["node", str(WORKER), str(sim), str(root)],
            input="".join(dump(q) + "\n" for q in requests),
            text=True,
            timeout=deadline - time.monotonic(),
        )
        return list(map(json.loads, result.splitlines()))

    records = batch([dict(fanout=g) for g in games])
    verify(len(records) == 256, "Incomplete panel")
    (evolved,) = batch([dict(games=[dict(g, program=expected["program"]) for g in games[::4]])])
    for key, group in [("baseline", [r["base"] for r in records[::4]]), ("evolved", evolved)]:
        counts = expected[key]
        moves = [
            line.split("|")[3] for b in group for line in b["log"] if line.startswith("|move|p1")
        ]
        verify(
            len(group) == 64
            and sum(map(won, group)) == counts["wins"]
            and len(moves) == counts["moves"]
            and all(moves.count(m) == n for m, n in counts["support"].items()),
            "Original replay mismatch",
        )
    requests = []
    for g, r in zip(games, records, strict=True):
        choices = r["nodes"][0]["choices"]
        verify(0 < len(choices) <= 6, "Invalid opening")
        requests.append(
            dict(games=[dict(g, trace=False, branch=dict(at=0, choice=c)) for c in choices])
        )
    forks = batch(requests)
    rows = []
    caps = sum(g["capped"] for g in evolved)
    executed = len(evolved)
    for i, (record, branches) in enumerate(zip(records, forks, strict=True)):
        base = record["base"]
        chosen, reply = base["commands"][0]
        choices = record["nodes"][0]["choices"]
        verify(len(branches) == len(choices) and chosen in choices, "Missing opening")
        for c, b in zip(choices, branches, strict=True):
            verify(b["commands"][0] == [c, reply], "Unpaired reply")
            if c == chosen:
                verify(
                    b["commands"] == base["commands"] and won(b) == won(base),
                    "Control did not reproduce",
                )
        executed += 1 + len(branches)
        caps += sum(b["capped"] for b in [base, *branches])
        if i % 4 == 0:
            rows.append(dict(foe=record["nodes"][0]["foe"], choices=choices, repeats=[]))
        verify(choices == rows[-1]["choices"], "Legal actions changed")
        rows[-1]["repeats"].append([chosen, reply, won(base), *[won(b) for b in branches]])
    atomic(out / f"paths-{k}.json", dict(records=records, forks=forks, evolved=evolved))
    return dict(panel=k, rows=rows, games=executed, caps=caps)


def summarize(panels):
    verify(
        [p["panel"] for p in panels] == list(range(5))
        and all(len(p["rows"]) == 64 for p in panels),
        "Incomplete panels",
    )
    groups = {}
    for panel in panels:
        for row in panel["rows"]:
            verify(
                len(row["repeats"]) == 4 and len(set(row["choices"])) == len(row["choices"]),
                "Bad repetitions",
            )
            for j, c in enumerate(row["choices"]):
                pairs = []
                for chosen, _, base, *wins in row["repeats"]:
                    verify(
                        len(wins) == len(row["choices"])
                        and base == wins[row["choices"].index(chosen)]
                        and set(wins) <= {0, 1},
                        "Broken control",
                    )
                    pairs.append([base, wins[j]])
                groups.setdefault(c, {}).setdefault(panel["panel"], []).append(pairs)
    rng = np.random.default_rng(44)
    results = {}
    for action, strata in groups.items():
        a = np.concatenate(list(strata.values()))
        diff = a[:, :, 1] - a[:, :, 0]
        draws = np.zeros(10000)
        for pairs in strata.values():
            d = np.diff(np.asarray(pairs), axis=2).mean(axis=(1, 2))
            draws += d[rng.integers(len(d), size=(10000, len(d)))].sum(axis=1)
        extra = diff[diff[:, 0] > 0, 1:].sum(axis=1)
        net = diff.sum(axis=1)
        results[action] = dict(
            matches=len(a),
            wins=a.sum(axis=(0, 1)).tolist(),
            gain=float(diff.mean()),
            interval=np.quantile(draws / len(a), [0.025, 0.975]).tolist(),
            helped=int((net > 0).sum()),
            hurt=int((net < 0).sum()),
            unchanged=int((net == 0).sum()),
            initial_gain=int(len(extra)),
            initial_loss=int((diff[:, 0] < 0).sum()),
            reversed=int((extra < 0).sum()),
            vanished=int((extra == 0).sum()),
            persisted=int((extra > 0).sum()),
        )
    return results


def run(deps, out):
    deadline = time.monotonic() + 600
    out.mkdir()
    root, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), compiled=compiled)
    atomic(out / "manifest.json", source)
    with ThreadPoolExecutor(5) as workers:
        panels = list(workers.map(lambda k: panel(root, sim, out, k, deadline), range(5)))
    summary = summarize(panels)
    atomic(
        out / "results.json",
        dict(
            **source,
            panels=panels,
            summary=summary,
            games=sum(p["games"] for p in panels),
            caps=sum(p["caps"] for p in panels),
        ),
    )
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

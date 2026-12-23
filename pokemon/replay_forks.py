"""Fork every legal decision with paired prefixes and saved replay logs."""

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision


def inputs(data):
    if isinstance(data, dict) and "facilities" in data:
        data = [g["inputs"] for row in data["facilities"].values() for g in row["games"]]
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("Expected games or an island receipt")
    for game in data:
        if not isinstance(game, dict) or not {"team", "rival", "seed", "aiSeed"} <= game.keys():
            raise ValueError("Each game needs parties and both random seeds")
        if (
            game.get("facility")
            or game.get("branch")
            or game.get("opening")
            or game.get("controller")
        ):
            raise ValueError("Select ordinary singles games without existing overrides")
    return data


def paired(base, result, at, choice):
    a, b = base["commands"], result["commands"]
    if len(b) <= at or a[:at] != b[:at] or b[at] != [choice, a[at][1]]:
        raise ValueError("Counterfactual changed the prefix or simultaneous reply")


def run(deps, games, out, workers=4, seconds=600, progress=None):
    if not 1 <= workers <= 16 or not 1 <= seconds <= 3600:
        raise ValueError("Workers 1–16, deadline 1–3600 seconds")
    games = inputs(games)
    root, sim, compiled = verified_inputs(deps)
    out.mkdir()
    deadline = time.monotonic() + seconds
    atomic(
        out / "manifest.json",
        dict(
            revision=revision(HERE),
            compiled=compiled,
            games=games,
            workers=workers,
            seconds=seconds,
        ),
    )

    def request(q):
        if (out / "STOP").exists():
            raise InterruptedError("STOP")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Deadline")
        with subprocess.Popen(
            ["node", str(WORKER), str(sim), str(root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            payload = json.dumps(q) + "\n"
            while True:
                try:
                    stdout, stderr = proc.communicate(
                        payload, timeout=min(0.25, max(0.01, deadline - time.monotonic()))
                    )
                    if proc.returncode:
                        raise RuntimeError(stderr)
                    return json.loads(stdout)
                except subprocess.TimeoutExpired:
                    payload = None
                    if (out / "STOP").exists() or time.monotonic() >= deadline:
                        proc.kill()
                        proc.communicate()
                        raise TimeoutError("Stopped or deadline") from None

    def one(index):
        game = dict(games[index], trace=True)
        fan = request(dict(fanout=game))
        base = fan["base"]
        jobs = [
            dict(game, branch=dict(at=node["at"], choice=choice))
            for node in fan["nodes"]
            for choice in node["choices"]
            if choice != base["commands"][node["at"]][0]
        ]
        results = request(dict(games=jobs)) if jobs else []
        if len(results) != len(jobs):
            raise ValueError("Incomplete branch batch")
        alternatives = iter(results)
        branches = []
        for node in fan["nodes"]:
            at = node["at"]
            for choice in node["choices"]:
                if choice == base["commands"][at][0]:
                    result = base
                else:
                    result = next(alternatives)
                paired(base, result, at, choice)
                name = f"game-{index}-decision-{at}-{choice.replace(' ', '-')}.json"
                atomic(out / name, result)
                branches.append(
                    dict(
                        at=at,
                        turn=node["turn"],
                        choice=choice,
                        forced=node["forced"],
                        active=node["active"],
                        moves=node["moves"],
                        bench=node["bench"],
                        winner=result["winner"],
                        capped=result["capped"],
                        replay=name,
                    )
                )
        atomic(out / f"base-{index}.json", base)
        row = dict(
            index=index,
            base=f"base-{index}.json",
            winner=base["winner"],
            capped=base["capped"],
            requests=len(fan["nodes"]),
            waits=sum(not n["choices"] for n in fan["nodes"]),
            branches=branches,
        )
        atomic(out / f"game-{index}.json", row)
        if progress is not None:
            progress(row)
        return row

    try:
        with ThreadPoolExecutor(workers) as executor:
            rows = list(executor.map(one, range(len(games))))
        summary = dict(
            games=len(rows),
            branches=sum(len(r["branches"]) for r in rows),
            flipped=sum(b["winner"] != r["winner"] for r in rows for b in r["branches"]),
            caps=sum(b["capped"] for r in rows for b in r["branches"]),
        )
        atomic(out / "results.json", dict(rows=rows, summary=summary))
        return summary
    except BaseException as exc:
        atomic(out / "failure.json", dict(error=type(exc).__name__, message=str(exc)))
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--p42", action="store_true")
    cli.add_argument("--panel", type=int, choices=range(5))
    cli.add_argument("--match", type=int, choices=range(64))
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--seconds", type=int, default=600)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if not args.p42 and (args.panel is not None or args.match is not None):
        cli.error("Panel and match require --p42")
    if args.p42:
        root, _, _ = verified_inputs(args.deps)
        team = json.loads((HERE / "results/p42.json").read_bytes())["team"]
        games = [
            dict(g, team=team, frontier=True)
            for k in range(5)
            if args.panel is None or args.panel == k
            for i, g in enumerate(schedule(Streak(root), f"P42-test-{k}", 64))
            if args.match is None or args.match == i
        ]
    else:
        games = inputs(json.loads(args.input.read_bytes()))
    print(json.dumps(run(args.deps, games, args.out, args.workers, args.seconds)))


if __name__ == "__main__":
    main()

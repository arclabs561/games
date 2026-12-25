"""P100. Compare players with the exact finalist builds and fresh Emerald opponents."""

import argparse
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.scale_audit import verify
from pokemon.tournament_run import Worker

ARMS = ("random", "standard", "mixed")
PLAYERS = ("local:p70", "plan", "search")
FILES = (
    "p100.py",
    "p100_player.js",
    "results/p98.json",
    "tournament_worker.js",
    "search_player.js",
    "plan_player.js",
    "generation_policy.js",
    "emerald_worker.js",
    "emerald_player.js",
    "emerald_script.js",
    "policy_v2.js",
    "emerald_streak.py",
    "emerald_probe.py",
)


def inputs(root):
    study = json.loads((HERE / "results/p98.json").read_bytes())
    teams = {(r["run"], r["arm"]): r["team"] for r in study["rows"] if r["arm"] in ARMS}
    verify(len(teams) == 72, "Incomplete finalists")
    tower = Streak(root)
    prior = [
        m
        for j in range(4)
        for game in schedule(tower, f"P100-prior-{j}", 70, True)
        for m in game["rival"]
    ]
    jobs = []
    for run in range(1, 25):
        for block in range(1, 5):
            tag = f"P100-{run}-{block}"
            rng = random.Random(tag + "-spot")
            position = block * 7 + rng.randrange(7)
            game = schedule(tower, tag, 70, True)[position]
            seed = rng.getrandbits(32)
            for arm in ARMS:
                jobs.append(
                    dict(
                        run=run,
                        arm=arm,
                        position=position + 1,
                        search_seed=seed,
                        game=dict(game, team=teams[run, arm], frontier=True, buildAware=True),
                    )
                )
    return jobs, prior


def score(worker, job, player, prior):
    game = job["game"]
    q = dict(
        job="play",
        rules="gen3",
        turns=1000,
        player=player,
        choices="entrant",
        rivalPlayer="tower",
        team=[dict(m, plainPP=True) for m in game["team"]],
        rival=[dict(m, plainPP=True) for m in game["rival"]],
        seed=game["seed"],
        aiSeed=job["search_seed"],
        rivalAiSeed=game["aiSeed"],
        trainer=game["trainer"],
        poolName="p100-native",
        samples=8,
        audit=True,
        trace=True,
        localPlayers={"local:p70": str(HERE / "p100_player.js")},
    )
    if prior is not None:
        q["pool"] = prior
    result = worker.ask(**q)
    log = result.pop("log")
    first = next((i for i, v in enumerate(log) if v == "|turn|1"), len(log))
    result["opening"] = next(
        (v.split("|")[3] for v in log[first:] if v.startswith(("|move|p1a:", "|switch|p1a:"))), None
    )
    return result, log


def run(deps, out, workers):
    verify(1 <= workers <= 6, "Worker limit")
    out.mkdir()
    start = time.monotonic()
    atomic(out / "status.json", {"stage": "prepare"})
    try:
        root, sim, engine = verified_inputs(deps)
        manifest: dict = dict(
            revision=revision(HERE), engine=engine, files={f: digest(HERE / f) for f in FILES}
        )
        atomic(out / "manifest.json", manifest)
        jobs, prior = inputs(root)
        atomic(out / "jobs.json", dict(jobs=jobs, prior=prior))
        with ExitStack() as stack:
            original = stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "emerald_worker.js"), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            processes = []
            for _ in range(workers):
                w = Worker(deps)
                stack.callback(w.close)
                processes.append(w)
            pool = stack.enter_context(ThreadPoolExecutor(workers))
            guard = Guard(
                [original, *[w.process for w in processes]], out, 1200 - (time.monotonic() - start)
            )
            stack.callback(guard.close)
            # Run the cheap controls first. Fail before search if the adapter changed the simulation.
            for i in range(0, len(jobs), 12):
                batch = jobs[i : i + 12]
                check = ask(original, dict(games=[j["game"] for j in batch]))
                for j, old in zip(batch, check, strict=True):
                    j["check"] = (old["winner"], old["turn"], old["capped"])
            assert original.stdin
            original.stdin.close()
            original.wait(timeout=10)
            atomic(out / "status.json", {"stage": "paired", "jobs": len(jobs)})

            def drive(index):
                worker = processes[index]
                result = []
                for offset in range(index, len(jobs), workers):
                    guard.check()
                    j = jobs[offset]
                    row = {k: j[k] for k in ("run", "position", "arm")}
                    logs = {}
                    for player in PLAYERS:
                        s, logs[player] = score(
                            worker,
                            j,
                            player,
                            prior if offset == index and player == "search" else None,
                        )
                        if player == "local:p70":
                            verify(
                                (s["winner"], s["turns"], s["capped"]) == j["check"],
                                f"P70 mismatch at {offset}",
                            )
                        row[player] = s
                    atomic(out / f"battle-{offset:03}.json", dict(row=row, logs=logs))
                    result.append((offset, row))
                return result

            records = sorted(pair for batch in pool.map(drive, range(workers)) for pair in batch)
            guard.check()
        verify([i for i, _ in records] == list(range(288)), "Incomplete")
        verify(all(digest(HERE / f) == h for f, h in manifest["files"].items()), "Source changes")
        atomic(
            out / "raw.json",
            dict(**manifest, jobs_sha256=digest(out / "jobs.json"), rows=[r for _, r in records]),
        )
        atomic(out / "status.json", dict(stage="complete", seconds=time.monotonic() - start))
    except BaseException as e:
        atomic(out / "status.json", dict(stage="failed", error=str(e)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    run(args.deps, args.out, args.workers)

"""Mutate and recombine whole builds within each previously sampled Tower lineup."""

import argparse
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
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p69_builds import ITEMS, Sampler, leaders, populate
from pokemon.scale_audit import verify

FILES = (
    "p69.py",
    "p69_builds.py",
    "p69_pool.py",
    "p18_validate.js",
    "emerald_player.js",
    "emerald_script.js",
    "emerald_worker.js",
    "emerald_encounters.py",
    "emerald_streak.py",
    "stat_goals.py",
    "move_routes.py",
    "move_inventory.py",
    "move_sources.py",
    "results/p67.json",
)
ARMS = ("evolved", "random")


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    try:
        root, sim, compiled = verified_inputs(deps)
        source = read(HERE / "results/p67.json")
        verify(source["engine"] == compiled and len(source["teams"]) == 210, "P67 drift")
        hashes = {f: digest(HERE / f) for f in FILES}
        manifest = dict(revision=revision(HERE), files=hashes, compiled=compiled, items=ITEMS)
        atomic(out / "manifest.json", manifest)
        rows: list[dict] = [
            dict(
                i=i,
                names=[m["species"] for m in t["team"]],
                builds=[],
                populations={arm: [] for arm in ARMS},
            )
            for i, t in enumerate(source["teams"])
        ]
        tower = Streak(root)
        with ExitStack() as stack:

            def node(worker):
                return stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / worker), str(sim), str(root)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )

            verifier = node("p18_validate.js")
            sampler = Sampler(root, verifier, source["species_pool"])
            workers = [node("emerald_worker.js") for _ in range(12)]
            executor = stack.enter_context(ThreadPoolExecutor(12))
            guard = Guard([verifier, *workers], out, max(1, 1200 - (time.monotonic() - start)))
            stack.callback(guard.close)

            def panel(label, n):
                schedules = [schedule(tower, f"P69-{label}-{i}", 70, True) for i in range(n)]
                atomic(out / f"{label}-panel.json", schedules)
                for proc in workers:
                    verify(ask(proc, dict(schedules=schedules)) == n, "Panel size")

            panel("rank", 3)
            ids = []
            for stage in range(5):
                guard.check()
                atomic(
                    out / "status.json",
                    dict(stage=stage, elapsed=time.monotonic() - start, rejected=sampler.rejected),
                )
                if stage == 4:
                    for row in rows:
                        row["winners"] = {
                            a: leaders(row["builds"], row["populations"][a][-1])[0] for a in ARMS
                        }
                    atomic(out / "frozen.json", rows)
                    panel("test", 8)
                else:
                    ids = [populate(row, sampler, stage) for row in rows]

                def batch(k, stage=stage, ids=ids):
                    proc = workers[k]
                    for i in range(k, len(rows), 12):
                        guard.check()
                        row = rows[i]
                        builds = row["builds"]
                        if stage == 4:
                            picks = [
                                0,
                                1,
                                2,
                                3,
                                row["winners"]["evolved"],
                                row["winners"]["random"],
                            ]
                            teams = [builds[j]["team"] for j in picks] + [
                                source["teams"][i]["team"]
                            ]
                        else:
                            teams = [builds[j]["team"] for j in ids[i]]
                        outcomes = ask(proc, dict(evaluateTeams=teams))
                        verify(len(outcomes) == len(teams), "Incomplete evaluation")
                        if stage == 4:
                            values = [v["lengths"] for v in outcomes]
                            row["test"] = dict(
                                founders=values[:4],
                                evolved=values[4],
                                random=values[5],
                                reference=values[6],
                            )
                            row["test_games"] = sum(v["games"] for v in outcomes)
                            row["test_caps"] = sum(v["caps"] for v in outcomes)
                        else:
                            for j, v in zip(ids[i], outcomes, strict=True):
                                builds[j].update(
                                    rank=v["lengths"], games=v["games"], caps=v["caps"]
                                )
                        atomic(out / f"row-{i}.json", row)

                list(executor.map(batch, range(12)))
                guard.check()
                atomic(out / f"stage-{stage}.json", rows)
        verify(all(digest(HERE / k) == v for k, v in hashes.items()), "Source drift")
        games = sum(r["test_games"] + sum(b["games"] for b in r["builds"]) for r in rows)
        caps = sum(r["test_caps"] + sum(b["caps"] for b in r["builds"]) for r in rows)
        verify(games <= 1793400, "Budget")
        record = dict(
            **manifest,
            rows=rows,
            games=games,
            caps=caps,
            rejected=dict(sampler.rejected),
            catalog=sampler.pool.summary,
            seconds=time.monotonic() - start,
        )
        atomic(out / "raw.json", record)
        atomic(out / "status.json", dict(phase="complete", seconds=record["seconds"], games=games))
    except BaseException as error:
        atomic(out / "status.json", dict(phase="failed", reason=str(error)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

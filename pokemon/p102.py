"""Matched Emerald IV and training probes on the complete P101 final practice field."""

import argparse
import hashlib
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from queue import Queue

from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, dump, revision, seed
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p101 import SCRIPTS
from pokemon.scale_audit import verify
from pokemon.stat_goals import STATS

N = 256
LIMIT = 3600
IVS = ("original", "random", "zero", "middle", "max")
LEVELS = {k: list(range(32)) for k in IVS}
LEVELS.update(training=[*range(0, 253, 4), 255], room=[], transfer=[])
RECHECK = ("original", "room", "transfer")
FILES = (*SCRIPTS, "emerald_ai.js", "p102.py", "results/p101.json")
SOURCE = HERE / "results/p101.json"


def stamp(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()


def field():
    study = json.loads(SOURCE.read_bytes())
    slots = [
        dict(run=r["run"], arm=r["arm"], rank=j, team=r["entries"][idx]["team"])
        for r in study["rows"]
        for j, idx in enumerate(r["rounds"][-1]["ranked"], 1)
    ]
    verify(len(slots) == 384, "Expected all final practice slots")
    return slots


def case(i, slots, tower):
    rng = random.Random(f"P102-case-{i}")
    sample = rng.choice(slots)
    slot, position = rng.randrange(3), rng.randint(15, 35)
    game = schedule(tower, f"P102-opponent-{i}", 35, True)[position - 1]
    iv_rng = random.Random(f"P102-ivs-{i}")
    return dict(
        **sample,
        i=i,
        slot=slot,
        position=position,
        game=game,
        random={s: iv_rng.randrange(32) for s in STATS},
    )


def variants(row, mode, stat):
    mon = row["team"][row["slot"]]
    ivs, evs = mon["ivs"], mon["evs"]
    if mode in IVS:
        if mode == "random":
            ivs = row["random"]
        elif mode != "original":
            ivs = dict.fromkeys(STATS, {"zero": 0, "middle": 15, "max": 31}[mode])
        return None, [(dict(ivs, **{stat: x}), evs) for x in LEVELS[mode]]
    if mode == "training":
        return None, [(ivs, dict(dict.fromkeys(STATS, 0), **{stat: x})) for x in LEVELS[mode]]
    if mode == "room":
        cap = min(255, 510 - sum(evs.values()) + evs[stat])
        return None, [(ivs, dict(evs, **{stat: x})) for x in [0, cap]]
    verify(mode == "transfer", "Unknown probe")
    donor = max((s for s in STATS if s != stat), key=evs.__getitem__)
    if evs[donor] < 64 or evs[stat] > 191:
        return None, []
    adjusted = evs.copy()
    adjusted[stat] += 64
    adjusted[donor] -= 64
    return donor, [(ivs, evs), (ivs, adjusted)]


def game_for(row, genes, tag=None):
    team = row["team"].copy()
    j = row["slot"]
    team[j] = dict(team[j], ivs=genes[0], evs=genes[1])
    game = dict(row["game"], team=team, frontier=True, buildAware=True)
    if tag:
        game.update(seed=seed(tag), aiSeed=random.Random(tag).getrandbits(32))
    return game


def jobs(row):
    keys, games, grid, donors = {}, [], {}, {}
    for mode in LEVELS:
        grid[mode] = {}
        for s in STATS:
            donor, pairs = variants(row, mode, s)
            if mode == "transfer":
                donors[s] = donor
            indices = []
            for ivs, evs in pairs:
                key = tuple(block[k] for block in (ivs, evs) for k in STATS)
                if key not in keys:
                    keys[key] = len(games)
                    games.append(game_for(row, (ivs, evs)))
                indices.append(keys[key])
            grid[mode][s] = indices
    return games, grid, donors


def probe(row, grid, results):
    todo, pairs = [], []
    for mode in RECHECK:
        for stat in STATS:
            idx = grid[mode][stat]
            if idx and results[idx[0]] == "1" and results[idx[-1]] != "1":
                pairs.append((mode, stat))
                _, v = variants(row, mode, stat)
                for j in range(32):
                    tag = f"P102-recheck-{row['i']}-{mode}-{stat}-{j}"
                    todo.extend(game_for(row, genes, tag) for genes in (v[0], v[-1]))
    return todo, pairs


def play(proc, games, guard):
    result = []
    for i in range(0, len(games), 32):
        guard.check()
        batch = games[i : i + 32]
        outcomes = ask(proc, {"games": batch})
        verify(len(batch) == len(outcomes), "Incomplete batch")
        for b in outcomes:
            verify(b["winner"] in ("p1", "p2", "") and type(b["capped"]) is bool, "Battle result")
            result.append("C" if b["capped"] else {"p1": "1", "p2": "0", "": "D"}[b["winner"]])
    return "".join(result)


def run(deps, out, workers):
    verify(1 <= workers <= 16, "Worker count")
    root, sim, engine = verified_inputs(deps)
    out.mkdir(exist_ok=True)
    manifest = out / "manifest.json"
    meta: dict
    config = dict(engine=engine, files={f: digest(HERE / f) for f in FILES})
    if manifest.exists():
        meta = json.loads(manifest.read_bytes())
        verify(meta["config"] == config, "Inputs changed")
    else:
        meta = dict(config=config, started=time.time(), revision=revision(HERE))
        atomic(manifest, meta)
    verify(not (out / "complete.json").exists(), "Already complete")
    identity = stamp(meta)
    deadline = meta["started"] + LIMIT
    slots, tower = field(), Streak(root)
    pool = Queue()
    total = 0

    def status(stage, done):
        atomic(
            out / "status.json",
            dict(
                stage=stage,
                done=done,
                workers=workers,
                games=total,
                seconds=time.time() - meta["started"],
            ),
        )

    done = 0
    status("running", done)
    try:
        with ExitStack() as stack:
            procs = []
            for _ in range(workers):
                proc = subprocess.Popen(
                    ["node", str(WORKER), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                procs.append(proc)
                stack.callback(proc.wait)
                stack.callback(proc.terminate)
                pool.put(proc)
            executor = stack.enter_context(ThreadPoolExecutor(workers))
            guard = Guard(procs, out, deadline - time.time())
            stack.callback(guard.close)

            def evaluate(row):
                guard.check()
                i = row["i"]
                path = out / f"case-{i:03}.json"
                inputs = stamp([identity, row])
                if path.exists():
                    saved = json.loads(path.read_bytes())
                    item = saved["item"]
                    verify(
                        saved["sha256"] == stamp(item) and item["input"] == inputs,
                        "Stale checkpoint",
                    )
                else:
                    worker = pool.get()
                    try:
                        games, grid, _ = jobs(row)
                        result = play(worker, games, guard)
                        further, _ = probe(row, grid, result)
                        follow = play(worker, further, guard)
                    finally:
                        pool.put(worker)
                    item = dict(input=inputs, result=result, follow=follow)
                    saved = dict(item=item, sha256=stamp(item))
                    atomic(path, saved)
                return i, saved["sha256"], len(item["result"]) + len(item["follow"])

            checks = [""] * N
            futures = [executor.submit(evaluate, case(i, slots, tower)) for i in range(N)]
            for f in as_completed(futures):
                i, checks_i, n = f.result()
                verify(n <= 2526 and not checks[i], "Cost or duplicate case")
                checks[i] = checks_i
                done += 1
                total += n
                status("running", done)
            guard.check()
            verify(all(digest(HERE / f) == h for f, h in config["files"].items()), "Source drift")
            verify(done == N and all(checks) and total <= 646656, "Incomplete")
            atomic(out / "complete.json", dict(identity=identity, checks=checks, games=total))
        status("complete", done)
    except BaseException:
        status("interrupted", done)
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=14)
    args = cli.parse_args()
    run(args.deps, args.out, args.workers)

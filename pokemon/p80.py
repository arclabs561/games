"""Screen all unordered Emerald trios once and confirm a frozen shortlist."""

import argparse
import fcntl
import hashlib
import math
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import combinations, islice
from pathlib import Path
from queue import Empty, Queue

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p41 import Guard
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p74 import SOURCES
from pokemon.p75 import ITEMS
from pokemon.p80_analysis import summarize
from pokemon.p80_field import prepare_field
from pokemon.scale_audit import verify

FIELD = math.comb(209, 3)
BLOCKS = 1465
BUDGET = FIELD + BLOCKS * 8 * 16 + 129 * 1024
FILES = (
    *SOURCES,
    "p75.py",
    "p76_pool.py",
    "p80.py",
    "p80_analysis.py",
    "p80_field.py",
    "overnight.py",
    "results/width.json",
    "results/p76.json",
    "results/p78.json",
)


def field(size):
    triples = [bytes(t) for t in combinations(range(size), 3)]
    random.Random("P80-field").shuffle(triples)
    order = random.Random("P80-order")
    packed = bytearray()
    for triple in triples:
        members = list(triple)
        order.shuffle(members)
        packed.extend(members)
    return bytes(packed)


def check_field(packed, size):
    total = math.comb(size, 3)
    verify(len(packed) == total * 3, "Truncated field")
    seen = bytearray(total)
    for k in range(0, len(packed), 3):
        a, b, c = sorted(packed[k : k + 3])
        verify(a < b < c < size, "Invalid trio")
        rank = math.comb(c, 3) + math.comb(b, 2) + a
        verify(not seen[rank], "Duplicate trio")
        seen[rank] = 1
    verify(all(seen), "Incomplete census")


def leaders(rows, n):
    return sorted(range(len(rows)), key=lambda i: -sum(rows[i]))[:n]


def check_batch(rows, count, width):
    verify(len(rows) == count, "Batch length")
    for r in rows:
        v = r["lengths"]
        verify(
            len(v) == width
            and all(type(x) is int and 0 <= x <= 70 for x in v)
            and sum(min(70, x + 1) for x in v) == r["games"]
            and type(r["caps"]) is int
            and 0 <= r["caps"] <= width,
            "Invalid streak data",
        )


def stamp(path, data):
    if path.exists():
        verify(read(path) == data, "Resume mismatch " + path.name)
    else:
        atomic(path, data)


def busy():
    processes = subprocess.check_output(["ps", "-Ax", "-o", "args="], text=True)
    return any(
        line.split() and Path(line.split()[0]).name == "node" and "p91_worker.js" in line
        for line in processes.splitlines()
    )


def ordered_batches(pool, task, jobs, workers):
    # Keep memory bounded and commit results in the original shuffled order.
    jobs = iter(jobs)
    pending = [pool.submit(task, j) for j in islice(jobs, 2 * workers)]
    while pending:
        yield pending.pop(0).result()
        for job in jobs:
            pending.append(pool.submit(task, job))
            break


def run(deps, out, workers, live):
    verify(1 <= workers <= 14, "Worker limit")
    out.mkdir(exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((out / "lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "manifest.json"
        start = read(manifest)["started"] if manifest.exists() else int(time.time())
        counters = dict(done=0, total=FIELD, games=0, screened=0, field=FIELD)

        def publish(stage):
            record = dict(**counters, stage=stage, updated=int(time.time()))
            atomic(out / "status.json", record)
            if live:
                from pokemon.gallery_login import STORE

                atomic(STORE / "census-progress.json", record)

        if (out / "result.json").exists():
            raise FileExistsError("Study already completed")
        publish("preparing")
        try:
            root, sim, engine = verified_inputs(deps)
            verify(engine == read(HERE / "results/p67.json")["engine"], "Engine drift")
            sha = read(manifest)["revision"] if manifest.exists() else revision(HERE)
            inputs = dict(
                revision=sha,
                compiled=engine,
                started=start,
                files={f: digest(HERE / f) for f in FILES},
            )
            stamp(manifest, inputs)
            procs = []

            def node(js):
                proc = stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / js), str(sim), str(root)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                procs.append(proc)
                return proc

            pool = stack.enter_context(ThreadPoolExecutor(workers))
            guard = Guard(procs, out, start + 72 * 3600 - time.time())
            stack.callback(guard.close)
            validator = node("p18_validate.js")
            changes = []
            presets = prepare_field(root, validator, changes=changes)
            stamp(out / "changes.json", changes)
            stamp(out / "presets.json", presets)
            names = sorted(presets)
            verify(len(names) == 209, "Catalog drift")
            ordered = field(len(names))
            check_field(ordered, len(names))
            path = out / "trios.bin"
            if path.exists():
                verify(path.read_bytes() == ordered, "Order changed")
            else:
                tmp = path.with_suffix(".part")
                tmp.write_bytes(ordered)
                tmp.replace(path)
            stamp(
                out / "field.json",
                dict(total=len(ordered) // 3, names=names, sha256=digest(path), items=list(ITEMS)),
            )

            def team(i):
                return [
                    dict(presets[names[v]], item=item)
                    for v, item in zip(ordered[3 * i : 3 * i + 3], ITEMS, strict=True)
                ]

            validator.terminate()
            validator.wait()
            while busy():
                guard.check()
                publish("queued")
                time.sleep(10)
            verify(
                all(digest(HERE / f) == h for f, h in inputs["files"].items()),
                "Inputs changed in queue",
            )
            tower = Streak(root)
            available = Queue()
            for _ in range(workers):
                available.put(node("emerald_worker.js"))

            def batch(job):
                stage, i, ids, panels = job
                guard.check()
                dst = out / f"{stage}-{i}.json"
                scheduled = panels if panels else [schedule(tower, f"P80-{stage}-{i}", 70, True)]
                parties = [team(k) for k in ids] if stage != "test" else ids
                key = hashlib.sha256(dump([stage, i, ids, scheduled]).encode()).hexdigest()
                stamp(
                    out / f"{stage}-{i}-schedule.json",
                    scheduled if stage != "retest" else {"common": "retest-panels.json"},
                )
                if dst.exists():
                    data = read(dst)
                    verify(
                        key == data["key"]
                        and data["sha"] == hashlib.sha256(dump(data["rows"]).encode()).hexdigest(),
                        "Corrupt batch",
                    )
                    rows = data["rows"]
                else:
                    while True:
                        guard.check()
                        try:
                            proc = available.get(timeout=1)
                            break
                        except Empty:
                            continue
                    try:
                        verify(
                            ask(proc, dict(schedules=scheduled)) == len(scheduled), "Schedule size"
                        )
                        rows = []
                        for at in range(0, len(parties), 32):
                            guard.check()
                            rows.extend(
                                ask(
                                    proc, dict(evaluateTeams=parties[at : at + 32], buildAware=True)
                                )
                            )
                    finally:
                        available.put(proc)
                    check_batch(rows, len(parties), len(scheduled))
                    atomic(
                        dst,
                        dict(
                            key=key, sha=hashlib.sha256(dump(rows).encode()).hexdigest(), rows=rows
                        ),
                    )
                check_batch(rows, len(parties), len(scheduled))
                return rows

            totals = {}

            def phase(stage, jobs, total):
                counters.update(total=total, done=0)
                publish(stage)
                caps = 0
                before = counters["games"]
                for rows in ordered_batches(pool, batch, jobs, workers):
                    counters["games"] += sum(r["games"] for r in rows)
                    caps += sum(r["caps"] for r in rows)
                    counters["done"] += sum(len(r["lengths"]) for r in rows)
                    if stage == "screen":
                        counters["screened"] = counters["done"]
                    verify(counters["done"] <= total and counters["games"] <= BUDGET * 70, "Budget")
                    publish(stage)
                    yield [r["lengths"] for r in rows]
                verify(counters["done"] == total, "Incomplete stage")
                totals[stage] = dict(starts=total, caps=caps, games=counters["games"] - before)

            def blocks():
                for i in range(BLOCKS):
                    yield (
                        "screen",
                        i,
                        list(range(i * FIELD // BLOCKS, (i + 1) * FIELD // BLOCKS)),
                        None,
                    )

            promoted = []
            for i, scores in enumerate(phase("screen", blocks(), FIELD)):
                promoted.extend(i * FIELD // BLOCKS + j for j in leaders(scores, 8))
            stamp(out / "promoted.json", promoted)
            panels = [schedule(tower, f"P80-retest-{i}", 70, True) for i in range(16)]
            stamp(out / "retest-panels.json", panels)
            jobs = (
                ("retest", i, promoted[i : i + 16], panels) for i in range(0, len(promoted), 16)
            )
            retest = [score for part in phase("retest", jobs, len(promoted) * 16) for score in part]
            frozen = [promoted[i] for i in leaders(retest, 128)]
            prior = read(HERE / "results/p76.json")["finalists"]
            ref = min(read(HERE / "results/p78.json")["summary"]["teams"], key=lambda r: r["rank"])
            teams = [team(i) for i in frozen] + [prior[ref["index"]]["team"]]
            stamp(out / "frozen.json", dict(ids=frozen, teams=teams))
            tests = (("test", i, teams, None) for i in range(1024))
            scores = [
                list(row)
                for row in zip(
                    *([r[0] for r in col] for col in phase("test", tests, 129 * 1024)), strict=True
                )
            ]
            verify(sum(v["starts"] for v in totals.values()) == BUDGET, "Starts")
            verify(all(digest(HERE / f) == h for f, h in inputs["files"].items()), "Source drift")
            result = dict(
                **inputs,
                totals=totals,
                teams=teams,
                scores=scores,
                summary=summarize(teams, scores),
            )
            guard.check()
            atomic(out / "result.json", result)
            publish("complete")
        except BaseException as error:
            publish("stopped" if isinstance(error, InterruptedError) else "failed")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run(args.deps, args.out, args.workers, args.live)

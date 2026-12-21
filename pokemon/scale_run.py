"""P11. Compare paired searches against archived level 50 Tower teams."""

import argparse
import fcntl
import hashlib
import io
import json
import os
import random
import shutil
import signal
import socket
import sys
import time
from collections import Counter, deque
from contextlib import ExitStack
from pathlib import Path

from pokemon.champion_pool import build
from pokemon.ecology_run import Evolution
from pokemon.ecology_state import restore, snapshot
from pokemon.mating import PREFERENCES, Ecology
from pokemon.overnight import HERE, Box, atomic, dump, revision, stamp
from pokemon.overnight_view import publish
from pokemon.race_store import Store
from pokemon.scale_bench import Fleet
from pokemon.scale_stats import CONDITIONS, summarize

ARMS = ("evolution", "control")


class ArchiveBox(Box):
    def sample(self, rng, count):
        while count > 0:
            yield from rng.sample(range(64), min(64, count))
            count -= 64


def initial(box, prefix, s):
    rng = random.Random(f"{prefix}-initial-{s}")
    parents = []
    keys = set()
    helper = Ecology(box, parents, rng)
    while len(parents) < 32:
        candidate = box.draw(rng, len(parents) < 16)
        key = helper.key(candidate)
        if key not in keys:
            parents.append(candidate)
            keys.add(key)
    return {
        a: (
            Ecology(box, parents, random.Random(f"{prefix}-{s}-{a}")),
            parents[:],
            deque(maxlen=1024),
        )
        for a in ARMS
    }


def source():
    files = [
        "scale_run.py",
        "scale_bench.py",
        "scale_stats.py",
        "champion_pool.py",
        "ecology_run.py",
        "ecology_state.py",
        "race_store.py",
        "race_schedule.py",
        "mating.py",
        "dome.js",
        "policy_v2.js",
        "dome_policy.js",
        "overnight.py",
        "dome.py",
        "tower.py",
        "stat_goals.py",
        "results/width.json",
        "results/duel.json",
    ]
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in files}


def team(raw):
    return (*map(tuple, raw[:3]), raw[3])


def stop(*_):
    raise TimeoutError("Deadline or stop signal")


class Scale(Evolution):
    def __init__(self, args, stack):
        self.args = args
        self.out = args.out
        self.art = args.portraits
        self.deadline = args.deadline
        self.start = time.time()
        self.prefix = "P11-smoke" if args.smoke else "P11"
        self.seeds, self.gens, self.panel_size = (1, 2, 140) if args.smoke else (20, 1000, 4900)
        self.selection = self.seeds * self.gens
        self.box = ArchiveBox(args.root, True)
        self.pool = build(args.p10, self.box)
        self.code = source()
        config = dict(
            prefix=self.prefix,
            workers=args.workers,
            schedule=args.schedule,
            deadline=args.deadline,
            source=self.code,
            engine=revision(args.sim),
            emerald=revision(args.root),
            pool=self.pool,
            python=sys.version,
            archive=hashlib.sha256(args.p10.read_bytes()).hexdigest(),
        )
        path = self.out / "manifest.json"
        if args.resume:
            manifest = json.loads(path.read_text())
            if (
                manifest["config"] != json.loads(dump(config))
                or (self.out / "results.json").exists()
            ):
                raise ValueError("Changed configuration or completed run")
            self.start = manifest["start"]
            attempts = list(self.out.glob("recovery-*.json"))
            if len(attempts) >= 2:
                raise ValueError("Recovery allowance exhausted")
            atomic(
                self.out / f"recovery-{len(attempts) + 1}.json",
                dict(start=args.started, pid=os.getpid()),
            )
        else:
            atomic(
                path,
                dict(
                    config=config,
                    start=self.start,
                    revision=revision(HERE),
                    host=socket.gethostname(),
                    command=sys.argv,
                    cost_usd=0,
                    stop=f"touch {self.out / 'STOP'}",
                ),
            )
        print(stamp(time.time()), "pid", os.getpid(), self.prefix, sys.argv, flush=True)
        self.store = Store(self.out / "checkpoints")
        self.step, saved = self.store.latest()
        self.state: dict = dict(
            status="running",
            seed=0,
            generation=0,
            round=0,
            games=0,
            cap=self.selection * 7888 + self.seeds * len(CONDITIONS) * 2 * self.panel_size,
            workers=args.workers,
            team=[],
            player="",
            wins=0,
            trials=0,
            history=[],
            deadline=stamp(self.deadline),
            phase="Preparing entrants",
            fresh="",
            capped=0,
        )
        self.siblings = {k: Counter() for k in PREFERENCES}
        self.frozen = []
        self.pop = {}
        if saved:
            self.state.update(saved["progress"])
            self.siblings = {k: Counter(v) for k, v in saved["siblings"].items()}
            self.frozen = [[team(t) for t in pair] for pair in saved["frozen"]]
            self.pop = {a: restore(self.box, record) for a, record in saved["pop"].items()}
        self.state.update(status="running", pid=os.getpid(), checkpoint=self.step)
        self.journal = io.StringIO()
        self.log = io.StringIO()
        self.batches = []
        self.update()
        self.fleet = Fleet(
            args.sim, self.box, self.pool["train"] + self.pool["test"], args.workers, stack
        )
        self.ticks = self.out / "races.jsonl"
        if args.resume:
            # Rebuild the derived gallery log from committed pairs only.
            tmp = self.ticks.with_suffix(".part")
            with tmp.open("w") as f:
                for i in range(1, min(self.step, self.selection) + 1):
                    self.tick(f, self.store.read(i)[1]["races"])
            tmp.replace(self.ticks)

    @staticmethod
    def tick(stream, races):
        for race in races:
            print(
                dump({k: race[k] for k in ("seed", "generation", "arm", "wins", "champion")}),
                file=stream,
            )

    def update(self):
        elapsed = max(0.001, time.time() - self.start)
        self.state.update(
            updated=stamp(time.time()), seconds=elapsed, rate=self.state["games"] / elapsed
        )
        atomic(self.out / "progress.json", self.state)
        publish(self.out, self.state, self.art)

    def guard(self):
        marker = self.out / "STOP"
        if time.time() >= self.deadline or (
            marker.exists() and marker.stat().st_mtime >= self.args.started
        ):
            stop()
        if shutil.disk_usage(self.out).free < 10 * 1024**3 or source() != self.code:
            raise RuntimeError("Storage shortage or source drift")

    def play(self, teams, opps, label, block=-1):
        count = len(teams) * len(opps)
        if self.state["games"] + count > self.state["cap"]:
            raise ValueError("Battle cap exceeded")
        label = self.prefix + "-" + label
        results, loads = self.fleet.play(teams, opps, label, self.args.schedule, block)
        self.batches.append(
            dict(
                teams=teams, opponents=opps, label=label, block=block, results=results, loads=loads
            )
        )
        self.state["games"] += count
        self.state["capped"] += sum(b[1] for row in results for b in row)
        return [[b[0] for b in row] for row in results]

    def save(self, **payload):
        records = {a: snapshot(*p) for a, p in self.pop.items()}
        self.store.commit(
            self.step + 1,
            dict(progress=self.state, pop=records, frozen=self.frozen, siblings=self.siblings),
            dict(batches=self.batches, **payload),
        )
        self.step += 1
        self.state["checkpoint"] = self.step
        self.batches = []
        if "races" in payload:
            with self.ticks.open("a") as f:
                self.tick(f, payload["races"])
        self.update()
        print(
            self.state["updated"],
            self.step,
            self.state["games"],
            round(self.state["rate"]),
            flush=True,
        )
        if self.args.pause_after == self.step:
            stop()

    def run(self):
        while self.step < self.selection:
            self.guard()
            s, g = divmod(self.step, self.gens)
            s += 1
            g += 1
            if g == 1:
                self.state["history"] = []
                self.pop = initial(self.box, self.prefix, s)
            self.journal = io.StringIO()
            for a in ARMS:
                eco, parents, history = self.pop[a]
                parents = self.race_pair(eco, parents, history, a, s, g)
                self.pop[a] = eco, parents, history
            if g == self.gens:
                self.frozen.append([self.pop[a][1][0] for a in ARMS])
                self.pop = {}
            races = [json.loads(line) for line in self.journal.getvalue().splitlines()]
            self.save(races=races)
        if len(self.frozen) != self.seeds:
            raise ValueError("Incomplete selection")
        atomic(self.out / "finalists.json", self.frozen)
        panel = list(self.box.sample(random.Random(self.prefix + "-test"), self.panel_size))
        offset = 0 if self.args.smoke else 64
        while self.step < self.selection + self.seeds * len(CONDITIONS):
            self.guard()
            s, i = divmod(self.step - self.selection, len(CONDITIONS))
            condition = CONDITIONS[i]
            pair = self.frozen[s]
            if condition == "damage":
                pair = [(*t[:3], "damage") for t in pair]
            self.state.update(
                seed=s + 1,
                phase=f"Frozen finalists • {condition}",
                round=0,
                team=[],
                player="",
                missed=[],
                wins=0,
                trials=0,
                history=[],
            )
            wins = self.play(pair, [o + offset for o in panel], "fresh", 98 + i if i >= 2 else -1)
            self.save(test=dict(seed=s + 1, condition=condition, panel=panel, wins=wins))
        if self.state["games"] != self.state["cap"]:
            raise ValueError("Wrong game count")
        self.guard()
        rows = [self.store.read(i)[1]["test"] for i in range(self.selection + 1, self.step + 1)]
        result = summarize(rows, self.pool["train" if self.args.smoke else "test"])
        result.update(
            fixture=self.args.smoke,
            finalists=self.frozen,
            siblings=self.siblings,
            games=self.state["games"],
            capped=self.state["capped"],
        )
        atomic(self.out / "results.json", result)
        self.state.update(
            status="completed",
            fresh="Fixture only"
            if self.args.smoke
            else "See results.json for the paired comparison.",
        )
        self.update()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("sim", "root", "portraits", "out", "p10"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(14, 16), required=True)
    p.add_argument("--schedule", choices=("static", "16", "32"), required=True)
    p.add_argument("--deadline", type=int, required=True)
    p.add_argument("--pause-after", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.started = time.time()
    remaining = args.deadline - args.started
    if not 0 < remaining <= (600 if args.smoke else 172800):
        p.error("Deadline outside authorized window")
    signal.signal(signal.SIGALRM, stop)
    signal.signal(signal.SIGTERM, stop)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    if not args.resume:
        args.out.mkdir()
    with ExitStack() as stack:
        lock = stack.enter_context((args.out / "lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = Scale(args, stack)
        try:
            run.run()
        except BaseException as exc:
            run.state.update(
                status="stopped"
                if isinstance(exc, (TimeoutError, KeyboardInterrupt))
                else "failed",
                error=repr(exc),
            )
            run.update()
            if not isinstance(exc, TimeoutError):
                raise


if __name__ == "__main__":
    main()

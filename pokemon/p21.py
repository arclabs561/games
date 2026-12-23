"""Local full-battle policy improvement. See experiments/plans/P21.md."""

import argparse
import gzip
import hashlib
import json
import random
import signal
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, identity, schedule
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p18 import spread
from pokemon.p20_tower import Tower
from pokemon.p21_net import Policy
from pokemon.p21_publish import publish
from pokemon.scale_audit import verify

CAP = 61000
SEEDS = 5
ROSTERS = HERE / "results/p20.json"


def rosters():
    source = json.loads(ROSTERS.read_bytes())["rows"]
    rows = [r for r in source if r["policy"] == "original" and r["seed"]]
    verify(len(rows) == 15, "Missing teams")
    return [r["team"] for r in rows], [
        dict(
            name=" / ".join(m["species"] for m in r["team"]),
            members=[m["species"] for m in r["team"]],
            heldout=r["arm"] == "random" or r["seed"] > 3,
            arm=r["arm"],
            seed=r["seed"],
        )
        for r in rows
    ]


def compare(base, learned, held):
    original = np.asarray(base, dtype=int)
    scores = np.asarray(learned, dtype=int)
    verify(
        scores.shape == (SEEDS, *original.shape) and original.ndim == 2, "Unaligned observations"
    )
    delta = scores - original
    result = spread(delta.mean(axis=1))
    result["rows"] = []
    for i, team in enumerate(original):
        diff = delta[:, i, :]
        result["rows"].append(
            dict(
                n=diff.size,
                base=int(team.sum()) * SEEDS,
                learned=int(scores[:, i, :].sum()),
                gains=int((diff == 1).sum()),
                losses=int((diff == -1).sum()),
            )
        )
    result["transfer"] = spread(delta[:, held, :].mean(axis=1))
    return result


class Workers:
    def __init__(self, stack, sim, out, n):
        self.out = out
        self.games = self.caps = self.training = 0
        self.schema = None
        self.workers = [
            stack.enter_context(
                subprocess.Popen(
                    ["node", str(WORKER), str(sim.resolve())],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(n)
        ]
        self.pool = stack.enter_context(ThreadPoolExecutor(n))
        # ExitStack unwinds in reverse order. Unblock readers before joining
        # executor threads, including when the main thread receives SIGALRM.
        stack.callback(self.abort_workers)

    def abort_workers(self):
        for proc in self.workers:
            if proc.poll() is None:
                proc.terminate()
        for proc in self.workers:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

    def play(self, mode, jobs, models):
        if self.games + len(jobs) * (6 if mode == "practice" else 1) > CAP:
            raise RuntimeError("P21 budget")

        def work(i):
            proc = self.workers[i]
            batches = {}
            result = []
            for j in range(i, len(jobs), len(self.workers)):
                batches.setdefault(jobs[j][0], []).append(j)
            for s, ids in batches.items():
                for start in range(0, len(ids), 12):
                    if (self.out / "STOP").exists():
                        raise RuntimeError("P21 STOP")
                    keys = ids[start : start + 12]
                    msg = dict(
                        batch=[jobs[k][1] for k in keys],
                        mode=mode,
                        model=models[s] if models else None,
                    )
                    data = ask(proc, msg)
                    result.extend(zip(keys, data["games"], strict=True))
            return result, data["names"]

        rows = {}
        for subset, names in self.pool.map(work, range(len(self.workers))):
            if self.schema is None:
                self.schema = names
            verify(names == self.schema, "Feature drift")
            rows.update(subset)
        verify(len(rows) == len(jobs), "Missing battles")
        played = sum(r["games"] for r in rows.values())
        self.games += played
        self.caps += sum(r["caps"] for r in rows.values())
        if mode in ("demo", "practice"):
            self.training += played
        return [rows[i] for i in range(len(jobs))]


def save_batch(path, jobs, answers):
    with gzip.open(path, "xt", compresslevel=1) as log:
        for (s, game), row in zip(jobs, answers, strict=True):
            print(dump([s, game, row]), file=log)


def train(out, root, sim, base, n):
    out.mkdir()
    start = time.monotonic()
    teams, labels = rosters()
    held = [i for i, t in enumerate(labels) if t["heldout"]]
    verify(len(held) == 9, "Bad split")
    tower = Tower(root, 100)
    manifest = dict(
        revision=revision(HERE),
        sim=revision(sim),
        source=revision(root),
        engine=identity(sim)["compiled"],
        rosters=hashlib.sha256(ROSTERS.read_bytes()).hexdigest(),
        workers=n,
        cost=0,
        host=socket.gethostname(),
        metamon_interface="0a00a759c9a4382a2877088d828302ec294a05a5",
        stop=str(out / "STOP"),
    )
    atomic(out / "manifest.json", manifest)
    report: dict = dict(
        status="training",
        games=0,
        samples=0,
        caps=0,
        teams=labels,
        checkpoints=[],
        revision=manifest["revision"],
        notes=[
            "Six lineups provided training games. The other nine test transfer to new teams. Individual species can overlap.",
            "Original means the unchanged tactical player. Each opponent panel is shared across teams and five independent training runs. The baseline is counted once per match-up in the simulator and reused in the paired comparison.",
        ],
    )

    def update():
        report.update(
            games=workers.games,
            samples=workers.training,
            caps=workers.caps,
            seconds=round(time.monotonic() - start, 2),
            updated=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        atomic(out / "report.json", report)
        if base:
            publish(base, root, report)
        print(report["status"], workers.games, len(report["checkpoints"]), flush=True)

    with ExitStack() as stack:
        workers = Workers(stack, sim, out, n)

        def panel(label, size):
            return schedule(tower, "P21-" + label, size)

        def batch(step, models):
            mode = "practice" if step else "demo"
            jobs = []
            for s in range(SEEDS):
                for i, t in enumerate(teams):
                    if i in held:
                        continue
                    tag = f"{mode}-{s}-{step}-{i}"
                    rng = random.Random("P21-choice-" + tag)
                    jobs.extend(
                        (s, dict(e, team=t, draw=rng.random()))
                        for e in panel(tag, 48 if step else 64)
                    )
            replies = workers.play(mode, jobs, models)
            save_batch(out / f"train-{step}.jsonl.gz", jobs, replies)
            examples = [[] for _ in range(SEEDS)]
            for (s, _), r in zip(jobs, replies, strict=True):
                examples[s].extend(r["examples"])
            return examples

        controls = {}

        def evaluate(step, models, split, diagnostics):
            size = 32 if split == "monitor" else 128
            if split not in controls:
                p = panel(split, size)
                tasks = [(0, dict(e, team=t)) for t in teams for e in p]
                answers = workers.play("base", tasks, [])
                save_batch(out / f"{split}-base.jsonl.gz", tasks, answers)
                controls[split] = tasks, answers
            tasks, answers = controls[split]
            jobs = [(s, g) for s in range(SEEDS) for _, g in tasks]
            observed = workers.play("test", jobs, models)
            save_batch(out / f"{split}-{step}.jsonl.gz", jobs, observed)
            original = np.array([a["win"] for a in answers]).reshape(len(teams), size)
            chosen = np.array([a["win"] for a in observed]).reshape(SEEDS, len(teams), size)
            stats = compare(original, chosen, held)
            label = (
                "Final test"
                if split == "test"
                else ("Imitation" if step == 0 else f"Practice {step}")
            )
            stats.update(
                step=step,
                split=split,
                label=label,
                samples=workers.training,
                diagnostics=diagnostics,
                opening_changes=sum(
                    a["opening"] != answers[i % len(answers)]["opening"]
                    for i, a in enumerate(observed)
                ),
                learned_caps=sum(a["caps"] for a in observed),
                base_caps=sum(a["caps"] for a in answers),
            )
            report["checkpoints"].append(stats)

        try:
            update()
            demos = batch(0, [])
            learners = [Policy(workers.schema, s) for s in range(SEEDS)]
            practice = [[] for _ in learners]
            models = []
            for step in range(5):
                if step:
                    for corpus, extra in zip(practice, batch(step, models), strict=True):
                        corpus.extend(extra)
                diagnostics = [
                    p.fit(demos[i], practice[i], 240 if step else 700)
                    for i, p in enumerate(learners)
                ]
                models = [p.weights() for p in learners]
                atomic(out / f"models-{step}.json", models)
                evaluate(step, models, "monitor", diagnostics)
                update()
            evaluate(4, models, "test", diagnostics)
            report["status"] = "completed"
            update()
        except BaseException as exc:
            report.update(status="failed", error=type(exc).__name__)
            update()
            raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "sim", "out", "publish"):
        cli.add_argument("--" + key, type=Path, required=key != "publish")
    cli.add_argument("--workers", type=int, choices=range(1, 11), default=10)
    args = cli.parse_args()

    def timeout(*_):
        raise TimeoutError("P21 deadline")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(1200)
    train(args.out, args.root, args.sim, args.publish, args.workers)

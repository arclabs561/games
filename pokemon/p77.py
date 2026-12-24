"""Compare fixed, resampled and inherited editing parameters on matched Tower lists."""

import argparse
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from queue import Queue

from pokemon.adaptive_edits import AdaptiveRefinement
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, atomic, revision
from pokemon.p41 import Guard
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p69_analysis import identity
from pokemon.p74 import SOURCES, best, evaluate
from pokemon.p74_builds import NoCrossError
from pokemon.p75 import ITEMS
from pokemon.p76_pool import prepare
from pokemon.scale_audit import verify

ARMS = ("fixed", "redraw", "inherit")
SEEDS = 28
WIDTH = 16


def founders(sampler, seed):
    rng = random.Random(f"P77-founders-{seed}")
    seen = set()
    result = []
    names = sorted(sampler.presets)
    for _ in range(10000):
        trio = rng.sample(names, 3)
        key = tuple(sorted(trio))
        if key in seen:
            continue
        team = [
            dict(sampler.presets[n], item=item)
            for n, item in zip(trio, rng.sample(ITEMS, 3), strict=True)
        ]
        if not sampler.accepted(team):
            continue
        seen.add(key)
        result.append(
            dict(
                team=team,
                stats=sampler.stats(team),
                states=[None] * 3,
                program=None,
                parents=[],
                op="founder",
                slot=None,
            )
        )
        if len(result) == WIDTH:
            return result
    raise ValueError("Founder budget")


def advance(row, sampler):
    last = row["rounds"][-1]
    builds = row["candidates"]
    seen = {identity(b["team"]) for b in builds}
    ids = sorted(last["ids"], key=lambda i: (-sum(last["scores"][str(i)]), i))[:2]
    for j in range(2, WIDTH):
        tag = f"P77-{row['seed']}-{len(row['rounds'])}-{j}"
        parents = random.Random(tag + "-parents")
        edits = random.Random(tag + "-edits")
        for retry in range(32):
            draws = [parents.sample(last["ids"], 3)]
            a = best(draws[0], last["scores"])
            draws.append(parents.sample([i for i in last["ids"] if i != a], 3))
            b = best(draws[1], last["scores"])
            try:
                child = sampler.child(
                    edits, builds[a], builds[b], seen, open_species=True, mode=row["arm"]
                )
                child.update(parents=[a, b], draws=draws, retries=retry, program=None)
                break
            except NoCrossError:
                sampler.rejected["pair"] += 1
        else:
            raise NoCrossError("Pair limit")
        ids.append(len(builds))
        builds.append(child)
    return ids


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    try:
        root, sim, engine = verified_inputs(deps)
        source = read(HERE / "results/p67.json")
        verify(engine == source["engine"] and len(source["teams"]) == 210, "Input drift")
        manifest: dict = dict(
            revision=revision(HERE),
            compiled=engine,
            files={
                f: digest(HERE / f)
                for f in (
                    *SOURCES,
                    "p75.py",
                    "p77.py",
                    "adaptive_edits.py",
                    "p76_pool.py",
                    "results/width.json",
                    "overnight.py",
                )
            },
            workers=14,
        )
        atomic(out / "manifest.json", manifest)
        tower = Streak(root)
        with ExitStack() as stack:

            def node(script):
                return stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / script), str(sim), str(root)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )

            validator = node("p18_validate.js")
            workers = [node("emerald_worker.js") for _ in range(14)]
            pool = stack.enter_context(ThreadPoolExecutor(14))
            guard = Guard([validator, *workers], out, 1200 - (time.monotonic() - start))
            stack.callback(guard.close)
            sampler = AdaptiveRefinement(root, validator, Box(root).names)
            sampler.presets = prepare(sampler, root)
            rows: list[list[dict]] = []
            for seed in range(SEEDS):
                start_pop = founders(sampler, seed)
                rows.append(
                    [
                        dict(seed=seed, arm=a, candidates=deepcopy(start_pop), rounds=[])
                        for a in ARMS
                    ]
                )
            atomic(out / "founders.json", rows)
            available = Queue()
            for w in workers:
                available.put(w)
            counts = {}

            def phase(label, n, groups):
                atomic(
                    out / "status.json",
                    dict(stage=label, seconds=time.monotonic() - start, counts=counts),
                )

                def work(seed):
                    guard.check()
                    panels = [
                        schedule(
                            tower,
                            f"P77-{label}-{j}" if label == "test" else f"P77-{seed}-{label}-{j}",
                            70,
                            True,
                        )
                        for j in range(n)
                    ]
                    atomic(out / f"{label}-{seed}.json", panels)
                    worker = available.get()
                    try:
                        return evaluate(worker, panels, groups[seed])
                    finally:
                        available.put(worker)

                results = list(pool.map(work, range(SEEDS)))
                guard.check()
                counts[label] = {
                    k: sum(c[k] for _, c in results)
                    for k in ("starts", "requested", "games", "caps")
                }
                return [scores for scores, _ in results]

            for g in range(7):
                entrants = []
                batches = []
                for group in rows:
                    ids = []
                    for r in group:
                        if g == 6:
                            ids.append(sorted({v["winner"] for v in r["rounds"]}))
                        else:
                            ids.append(advance(r, sampler) if g else list(range(WIDTH)))
                    entrants.append(ids)
                    batches.append(
                        [r["candidates"][i] for r, idx in zip(group, ids, strict=True) for i in idx]
                    )
                stage = f"round-{g}" if g < 6 else "select"
                values = phase(stage, 2 if g < 6 else 6, batches)
                for group, indices, v in zip(rows, entrants, values, strict=True):
                    it = iter(v)
                    for r, ids in zip(group, indices, strict=True):
                        scores = {str(i): next(it) for i in ids}
                        panel = dict(ids=ids, scores=scores, winner=best(ids, scores))
                        if g == 6:
                            r["selection"] = panel
                        else:
                            r["rounds"].append(panel)
                    verify(next(it, None) is None, "Unused scores")
                if g == 1:
                    verify(
                        all(
                            group[1]["candidates"] == group[2]["candidates"]
                            and group[1]["rounds"] == group[2]["rounds"]
                            for group in rows
                        ),
                        "Unpaired first update",
                    )
                atomic(out / f"{stage}.json", rows)
            atomic(out / "frozen.json", rows)
            batches = [[r["candidates"][r["selection"]["winner"]] for r in group] for group in rows]
            for group, results in zip(rows, phase("test", 24, batches), strict=True):
                for r, v in zip(group, results, strict=True):
                    r["test"] = v
        totals = {k: sum(v[k] for v in counts.values()) for k in counts["test"]}
        verify(totals["requested"] <= 21168 and totals["games"] <= 1481760, "Budget")
        verify(all(digest(HERE / f) == h for f, h in manifest["files"].items()), "Code drift")
        record = dict(
            **manifest,
            rows=rows,
            counts=counts,
            totals=totals,
            seconds=time.monotonic() - start,
            rejected=dict(sampler.rejected),
        )
        atomic(out / "raw.json", record)
        atomic(out / "status.json", dict(stage="complete", **totals, seconds=record["seconds"]))
    except BaseException as error:
        atomic(out / "status.json", dict(stage="failed", reason=str(error)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.deps, args.out)

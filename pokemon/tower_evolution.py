"""Run matched evolutionary trials with fresh lists and an isolated final test."""

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from queue import Queue

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, atomic, revision
from pokemon.p41 import Guard
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p74 import SOURCES, best, evaluate
from pokemon.p76_pool import prepare
from pokemon.scale_audit import verify


def run_trial(
    deps,
    out,
    *,
    label_prefix,
    seeds,
    arms,
    width,
    rounds,
    cases,
    workers_count,
    timeout,
    sources,
    sampler_type,
    founders,
    advance,
):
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
                    "tower_evolution.py",
                    "p76_pool.py",
                    "results/width.json",
                    "overnight.py",
                    *sources,
                )
            },
            workers=workers_count,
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
            workers = [node("emerald_worker.js") for _ in range(workers_count)]
            pool = stack.enter_context(ThreadPoolExecutor(workers_count))
            guard = Guard([validator, *workers], out, timeout - (time.monotonic() - start))
            stack.callback(guard.close)
            sampler = sampler_type(root, validator, Box(root).names)
            sampler.presets = prepare(sampler, root)
            rows: list[list[dict]] = []
            for seed in range(seeds):
                start_pop = founders(sampler, seed)
                rows.append(
                    [
                        dict(seed=seed, arm=a, candidates=deepcopy(start_pop), rounds=[])
                        for a in arms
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
                            f"{label_prefix}-{label}-{j}"
                            if label == "test"
                            else f"{label_prefix}-{seed}-{label}-{j}",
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

                results = list(pool.map(work, range(seeds)))
                guard.check()
                counts[label] = {
                    k: sum(c[k] for _, c in results)
                    for k in ("starts", "requested", "games", "caps")
                }
                return [scores for scores, _ in results]

            for g in range(rounds + 1):
                entrants = []
                batches = []
                for group in rows:
                    ids = []
                    for r in group:
                        if g == rounds:
                            ids.append(sorted({v["winner"] for v in r["rounds"]}))
                        else:
                            ids.append(advance(r, sampler) if g else list(range(width)))
                    entrants.append(ids)
                    batches.append(
                        [r["candidates"][i] for r, idx in zip(group, ids, strict=True) for i in idx]
                    )
                stage = f"round-{g}" if g < rounds else "select"
                values = phase(stage, cases if g < rounds else 6, batches)
                for group, indices, v in zip(rows, entrants, values, strict=True):
                    it = iter(v)
                    for r, ids in zip(group, indices, strict=True):
                        scores = {str(i): next(it) for i in ids}
                        panel = dict(ids=ids, scores=scores, winner=best(ids, scores))
                        if g == rounds:
                            r["selection"] = panel
                        else:
                            r["rounds"].append(panel)
                    verify(next(it, None) is None, "Unused scores")
                if g == 0:
                    verify(
                        all(
                            all(r["rounds"] == group[0]["rounds"] for r in group) for group in rows
                        ),
                        "Unpaired founders",
                    )
                atomic(out / f"{stage}.json", rows)
            atomic(out / "frozen.json", rows)
            batches = [[r["candidates"][r["selection"]["winner"]] for r in group] for group in rows]
            for group, results in zip(rows, phase("test", 24, batches), strict=True):
                for r, v in zip(group, results, strict=True):
                    r["test"] = v
        totals = {k: sum(v[k] for v in counts.values()) for k in counts["test"]}
        limit = seeds * len(arms) * (rounds * width * cases + rounds * 6 + 24)
        verify(totals["requested"] <= limit and totals["games"] <= 70 * limit, "Budget")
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

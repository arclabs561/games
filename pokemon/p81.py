"""Extend the P80 screen with every missing lead and reserve permutation."""

import argparse
import fcntl
import hashlib
import time
from functools import lru_cache
from pathlib import Path

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, dump, revision
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p80 import BLOCKS, FIELD, ITEMS, check_batch, check_field, ordered_batches, stamp
from pokemon.p81_analysis import summarize
from pokemon.p81_orders import ORDERS, farm, live_counts, variants
from pokemon.scale_audit import verify

ORDERED = 6 * FIELD
PROMOTED = BLOCKS * 8
BUDGET = 256 * 6 + 5 * FIELD + PROMOTED * 6 * 16 + 129 * 6 * 1024


def signature(data):
    return hashlib.sha256(dump(data).encode()).hexdigest()


def indices(block):
    return range(block * FIELD // BLOCKS, (block + 1) * FIELD // BLOCKS)


def pick(rows, ids, n):
    """Choose an order within a species set before ranking distinct sets."""
    verify(len(rows) == len(ids) and all(len(v) == 6 for v in rows), "Order coverage")
    best = [max(range(6), key=v.__getitem__) for v in rows]
    ranked = sorted(range(len(ids)), key=lambda j: (-rows[j][best[j]], ids[j]))
    return [(ids[j], best[j]) for j in ranked[:n]]


def checkpoint(out, label, key, run, entries, width):
    path = out / (label + ".json")
    if path.exists():
        record = read(path)
        rows = record["rows"]
        verify(record["key"] == key and record["sha"] == signature(rows), "Corrupt checkpoint")
    else:
        rows = run()
        check_batch(rows, entries, width)
        atomic(path, dict(key=key, sha=signature(rows), rows=rows))
    check_batch(rows, entries, width)
    return rows


def run(deps, prior, out, workers, live):
    reference = read(HERE / "results/p80.json")
    example = read(out / "orders.json")
    verify(
        example == read(HERE / "results/p81-orders.json")
        and example["reference"] == digest(HERE / "results/p80.json"),
        "Order demonstration",
    )
    verify(
        read(prior / "status.json")["stage"] == "complete"
        and read(prior / "result.json") == reference,
        "Missing P80",
    )
    root, sim, engine = verified_inputs(deps)
    verify(engine == reference["compiled"], "Engine drift")
    files = dict(reference["files"])
    # Only the equivalent ability lookup may differ from P80.
    files["emerald_script.js"] = "0bfc59e2ce20f0c867c9fbe935fd3bff9be46c27397fd73df3a731d4b8c8ba02"
    verify(all(digest(HERE / f) == sha for f, sha in files.items()), "P80 source drift")
    for f in (
        "p81.py",
        "p81_analysis.py",
        "p81_orders.py",
        "results/p80.json",
        "results/p81-orders.json",
    ):
        files[f] = digest(HERE / f)
    presets = read(prior / "presets.json")
    names = sorted(presets)
    packed = (prior / "trios.bin").read_bytes()
    verify(len(names) == 209, "Catalog drift")
    check_field(packed, len(names))
    verify(len(set(ORDERS)) == 6 and ORDERS[0] == (0, 1, 2), "Permutation basis")
    manifest = out / "manifest.json"
    info: dict = dict(
        revision=read(manifest)["revision"] if manifest.exists() else revision(HERE),
        files=files,
        engine=engine,
        order=digest(prior / "trios.bin"),
        presets=digest(prior / "presets.json"),
        started=example["started"],
        workers=workers,
    )
    verify(
        info["order"] == "89b46a752b119ad0666b3d2108c9ce786daae8b1840e2c1e5ccf9610c985610e"
        and info["presets"] == "3ecb3635f1290e4e190c9255a2d0c2b5a287eafa9603fe34074473bfbc393740",
        "Original preset or order assignment changed",
    )
    stamp(manifest, info)
    tower = Streak(root)

    # Reconstruct the first-pass party before permuting its complete members.
    slots = [[dict(presets[name], item=item) for name in names] for item in ITEMS]

    def team(i):
        return [slots[j][packed[3 * i + j]] for j in range(3)]

    @lru_cache(maxsize=20)
    def original(block):
        label = f"screen-{block}"
        panels = read(prior / (label + "-schedule.json"))
        verify(panels == [schedule(tower, "P80-" + label, 70, True)], "Unmatched trainer list")
        base = read(prior / (label + ".json"))
        ids = list(indices(block))
        verify(
            base["key"] == signature(["screen", block, ids, panels])
            and signature(base["rows"]) == base["sha"],
            "P80 block mismatch",
        )
        check_batch(base["rows"], len(ids), 1)
        return panels, [r["lengths"][0] for r in base["rows"]], base["key"]

    progress: dict = dict(
        stage="preparing",
        field=ORDERED,
        screened=FIELD,
        done=0,
        total=FIELD * 5,
        games=example["games"],
    )
    totals = dict(orders=dict(starts=1536, caps=example["caps"], games=example["games"]))

    def notify():
        atomic(out / "status.json", progress)
        if live:
            live_counts(progress)

    with farm(root, sim, out, workers, info["started"] + 72 * 3600 - time.time()) as (
        pool,
        evaluate,
        guard,
    ):

        def phase(stage, jobs, task, total):
            progress.update(stage=stage, done=0, total=total)
            notify()
            counts = dict(starts=0, games=0, caps=0)
            for rows in ordered_batches(pool, task, jobs, workers):
                guard.check()
                batch = sum(len(r["lengths"]) for r in rows)
                counts["starts"] += batch
                progress["done"] += batch
                games = sum(r["games"] for r in rows)
                counts["games"] += games
                counts["caps"] += sum(r["caps"] for r in rows)
                progress["games"] += games
                if stage == "screen":
                    progress["screened"] += batch
                verify(progress["done"] <= total and progress["games"] <= 70 * BUDGET, "Budget")
                notify()
                yield [r["lengths"] for r in rows]
            verify(progress["done"] == total, "Missing batch")
            totals[stage] = counts

        def screen(job):
            i, k = job
            panels, _, key = original(i)
            ids = indices(i)

            def play():
                order = ORDERS[k]
                parties = [[slots[j][packed[3 * t + j]] for j in order] for t in ids]
                return evaluate(parties, panels)

            return checkpoint(out, f"screen-{i}-{k}", signature([key, k]), play, len(ids), 1)

        promoted = []
        jobs = ((i, k) for i in range(BLOCKS) for k in range(1, 6))
        columns = []
        for j, column in enumerate(phase("screen", jobs, screen, 5 * FIELD)):
            columns.append([v[0] for v in column])
            if len(columns) == 5:
                block = j // 5
                matrix = list(zip(original(block)[1], *columns, strict=True))
                promoted.extend(i for i, _ in pick(matrix, indices(block), 8))
                columns = []
        verify(progress["screened"] == ORDERED and len(set(promoted)) == PROMOTED, "Coverage")
        stamp(out / "promoted.json", promoted)
        panels = [schedule(tower, f"P81-retest-{i}", 70, True) for i in range(16)]
        stamp(out / "retest-panels.json", panels)
        panel_key = signature(panels)

        def retest(i):
            ids = promoted[i : i + 8]
            return checkpoint(
                out,
                f"retest-{i}",
                signature([panel_key, ids]),
                lambda: evaluate([t for j in ids for t in variants(team(j))], panels),
                6 * len(ids),
                16,
            )

        means = []
        for rows in phase("retest", range(0, PROMOTED, 8), retest, PROMOTED * 6 * 16):
            means.extend([sum(r) for r in rows[i : i + 6]] for i in range(0, len(rows), 6))
        best = pick(means, promoted, 128)
        picks = [k for _, k in best]
        originals = [team(i) for i, _ in best] + [reference["teams"][0]]
        teams = [t for trio in originals for t in variants(trio)]
        stamp(out / "frozen.json", dict(best=[list(b) for b in best], originals=originals))
        frozen = signature(teams)

        def test(i):
            panel = [schedule(tower, f"P81-test-{i}", 70, True)]
            stamp(out / f"test-{i}-schedule.json", panel)
            return checkpoint(
                out,
                f"test-{i}",
                signature([frozen, i, panel]),
                lambda: evaluate(teams, panel),
                len(teams),
                1,
            )

        scores = [[] for _ in teams]
        for rows in phase("test", range(1024), test, len(teams) * 1024):
            for col, row in zip(scores, rows, strict=True):
                col.extend(row)
        verify(sum(t["starts"] for t in totals.values()) == BUDGET, "Final budget")
        verify(all(digest(HERE / f) == sha for f, sha in files.items()), "Source drift")
        result = dict(
            **info,
            totals=totals,
            originals=originals,
            picks=picks,
            scores=scores,
            summary=summarize(scores, picks),
        )
        guard.check()
        atomic(out / "result.json", result)
        stamp(HERE / "results/p81.json", result)
        progress["stage"] = "complete"
        notify()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for path in ("out", "prior", "deps"):
        cli.add_argument("--" + path, required=True, type=Path)
    cli.add_argument("--workers", type=int, default=14)
    cli.add_argument("--live", action="store_true")
    args = cli.parse_args()
    with (args.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args.deps, args.prior, args.out, args.workers, args.live)
        except BaseException as error:
            last = read(args.out / "status.json")
            last.update(stage="stopped" if isinstance(error, InterruptedError) else "failed")
            atomic(args.out / "status.json", last)
            if args.live:
                live_counts(last)
            raise

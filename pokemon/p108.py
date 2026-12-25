"""Bounded matched P108 expanded crossover trial."""

import argparse
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np

from pokemon import p98_ops, p101, p108_ops
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p74_builds import OpenRefinement
from pokemon.p76_pool import prepare
from pokemon.p98 import restrict_routes
from pokemon.p101_play import Judge
from pokemon.p101_selection import rank

RUNS, TESTS = 12, 8
ARMS = ("positional", "expanded")


def interval(delta):
    """Resample paired independent run means."""
    values = np.asarray(delta, dtype=float)
    if values.shape != (RUNS, TESTS):
        raise ValueError("Expected twelve paired runs with eight attempts")
    rng = np.random.default_rng(108)
    runs = rng.integers(RUNS, size=(10000, RUNS))
    means = values.mean(axis=1)
    sampled = means[runs].mean(axis=1)
    return dict(
        mean=float(means.mean()),
        interval=np.quantile(sampled, [0.025, 0.975]).tolist(),
        sd=float(means.std(ddof=1)),
        mde=2.8 * float(means.std(ddof=1)) / RUNS**0.5,
        run_range=[float(means.min()), float(means.max())],
        iqm=float(np.sort(means)[3:9].mean()),
        runs=means.tolist(),
    )


def diagnostics(row):
    return dict(Counter(c.get("p108_origin", "other") for c in row["candidates"][8:]))


def run(deps, out):
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Use a fresh output directory; no silent reruns")
    (out / "matches").mkdir()
    root, sim, engine = verified_inputs(deps)
    files = {
        f: digest(HERE / f)
        for f in (*p101.SCRIPTS, "p108.py", "p108_ops.py", "p105.py", "team_genome.py")
    }
    manifest = dict(
        revision=revision(HERE),
        files=files,
        engine=engine,
        started=start,
        workers=5,
        dollars=0,
        plan_sha256=digest(HERE.parent / "experiments/plans/P108.md"),
    )
    atomic(out / "manifest.json", manifest)

    def status(stage):
        atomic(out / "status.json", dict(stage=stage, seconds=time.time() - start))

    try:
        tower = Streak(root)
        prior = [m for game in schedule(tower, "P108-prior", 70, True) for m in game["rival"]]
        with ExitStack() as stack:
            validator = stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "p18_validate.js"), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            judges = [Judge(deps, prior) for _ in range(5)]
            for judge in judges:
                stack.callback(judge.close)
            executor = stack.enter_context(ThreadPoolExecutor(5))
            guard = Guard(
                [validator, *[j.process for j in judges]], out, 1200 - (time.time() - start)
            )
            stack.callback(guard.close)
            matches = p101.Matches(
                out / "matches", guard, judges, executor, p101.fingerprint([files, engine])
            )
            sampler = OpenRefinement(root, validator, Box(root).names)
            sampler.presets = prepare(sampler, root)
            restrict_routes(sampler.pool)
            p98_ops.configure(sampler, root)
            rows: list[dict] = []
            for i in range(1, RUNS + 1):
                status(f"founders-{i}")
                first = p101.founders(sampler, f"P108-{i}")[:8]
                rows.extend(
                    dict(
                        run=f"P108-{i}",
                        index=i,
                        arm=a,
                        candidates=deepcopy(first),
                        rounds=[],
                    )
                    for a in ARMS
                )
            schedules = {}
            for generation in range(4):
                status(f"practice-{generation}")
                panels = {
                    f"P108-{i}": [
                        schedule(tower, f"P108-{i}-practice-{generation}-{j}", 70, True)
                        for j in range(2)
                    ]
                    for i in range(1, RUNS + 1)
                }
                schedules[str(generation)] = panels
                entries = []
                for row in rows:
                    if not generation:
                        ids = list(range(8))
                    else:
                        ids = p108_ops.advance(sampler, row, generation, legacy_proposals=True)
                    entries.append(ids)
                scores = p101.practice(matches, rows, panels, entries)
                for row, ids, score in zip(rows, entries, scores, strict=True):
                    ordered = rank(ids, score, f"P108-{row['index']}-{generation}-rank")
                    row["rounds"].append(
                        dict(ids=ids, scores=score, winner=ordered[0], ranked=ordered)
                    )
                atomic(out / f"round-{generation}.json", rows)
            atomic(out / "frozen.json", rows)
            status("held-out")
            panels = {
                f"P108-{i}": [
                    schedule(tower, f"P108-{i}-heldout-{j}", 70, True) for j in range(TESTS)
                ]
                for i in range(1, RUNS + 1)
            }
            schedules["heldout"] = panels
            atomic(out / "schedules.json", schedules)
            values = p101.practice(
                matches, rows, panels, [[r["rounds"][-1]["winner"]] for r in rows]
            )
            results = []
            for row, scores in zip(rows, values, strict=True):
                results.append(
                    dict(
                        run=row["index"],
                        arm=row["arm"],
                        champion=row["rounds"][-1]["winner"],
                        streaks=next(iter(scores.values())),
                        diagnostics=diagnostics(row),
                        rejected=row.get("proposals", []),
                        choices=row.get("choices", []),
                        entries=row["candidates"],
                        rounds=row["rounds"],
                    )
                )
            assert matches.requested == 1728
            assert all(digest(HERE / f) == h for f, h in files.items())
            raw = dict(
                **manifest,
                rows=results,
                requested=matches.requested,
                unique=len(matches.jobs),
                wall=time.time() - start,
                rejected=dict(sampler.rejected),
            )
            atomic(out / "raw.json", raw)
            report(raw)
            status("complete")
    except BaseException:
        status("interrupted")
        raise


def report(raw):
    rows = raw["rows"]
    delta = [
        [b - a for a, b in zip(rows[2 * i]["streaks"], rows[2 * i + 1]["streaks"], strict=True)]
        for i in range(RUNS)
    ]
    summary = interval(delta)
    means = {arm: float(np.mean([r["streaks"] for r in rows if r["arm"] == arm])) for arm in ARMS}
    counts = {
        arm: dict(sum((Counter(r["diagnostics"]) for r in rows if r["arm"] == arm), Counter()))
        for arm in ARMS
    }
    result = dict(
        plan="P108",
        status="complete",
        revision=raw["revision"],
        runs=RUNS,
        tests=TESTS,
        arms=means,
        primary=summary,
        counts=counts,
        rows=rows,
        requested=raw["requested"],
        unique=raw["unique"],
        wall=raw["wall"],
        dollars=0,
        files=raw["files"],
        engine=raw["engine"],
        advance=summary["mean"] > 1 and summary["interval"][0] > 0,
    )
    atomic(HERE / "results/p108.json", result)
    lo, hi = summary["interval"]
    text = f"""# P108: expanded whole-member crossover

Expanded minus positional held-out mean streak: {summary["mean"]:.2f} wins
(95% bootstrap of paired run means {lo:.2f} to {hi:.2f}).
Positional {means["positional"]:.2f}; expanded {means["expanded"]:.2f}.
Twelve paired searches, three generations, eight entrants, two practice
streaks per round and eight fresh held-out streaks; P70 only.
The one-win advancement gate {"passed" if result["advance"] else "did not pass"}.
Underpowered for small gains; no equivalence claim.

Paired SD {summary["sd"]:.2f}; descriptive MDE {summary["mde"]:.2f};
IQM {summary["iqm"]:.2f}; range {summary["run_range"]}.
Requested {raw["requested"]}; unique {raw["unique"]};
runtime {raw["wall"]:.1f} seconds, five workers, $0.

| Arm | Accepted slot origins |
| --- | --- |
"""
    for arm, c in counts.items():
        text += f"| {arm} | {c} |\n"
    text += "\nEach update retains one elite, adds one immigrant, two whole-member slots, three standard P98 varied slots and one intentional copied-first edit slot. Exhaustion creates a labeled fresh fallback, never clone padding. Only unmatched mappings differ between arms. Whole-member enumeration and outer admission preserve move order; the frozen P98 inner gate can still suppress pure move-order edits. Full entries, rounds, masks, mappings, shuffle provenance and actual contributions are in p108.json. Coverage alone does not establish stronger teams.\n"
    (HERE / "results/p108.md").write_text(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

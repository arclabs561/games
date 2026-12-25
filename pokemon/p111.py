"""Bounded matched P111 memetic local refinement trial."""

import argparse
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np

from pokemon import p98_ops, p101, p111_ops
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

RUNS, TESTS = 12, 8
ARMS = ("ordinary", "memetic")


def interval(delta):
    """Resample paired independent run means."""
    values = np.asarray(delta, dtype=float)
    if values.shape != (RUNS, TESTS):
        raise ValueError("Expected twelve paired runs with eight attempts")
    rng = np.random.default_rng(111)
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
    return dict(Counter(c.get("p111_origin", "other") for c in row["candidates"][6:]))


def run(deps, out):
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Use a fresh output directory; no silent reruns")
    (out / "matches").mkdir()
    root, sim, engine = verified_inputs(deps)
    files = {
        f: digest(HERE / f) for f in (*p101.SCRIPTS, "p111.py", "p111_ops.py", "team_genome.py")
    }
    manifest = dict(
        revision=revision(HERE),
        files=files,
        engine=engine,
        started=start,
        workers=3,
        dollars=0,
        plan_sha256=digest(HERE.parent / "experiments/plans/P111.md"),
    )
    atomic(out / "manifest.json", manifest)

    def status(stage):
        atomic(out / "status.json", dict(stage=stage, seconds=time.time() - start))

    try:
        tower = Streak(root)
        prior = [m for game in schedule(tower, "P111-prior", 70, True) for m in game["rival"]]
        with ExitStack() as stack:
            validator = stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "p18_validate.js"), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            judges = [Judge(deps, prior) for _ in range(3)]
            for judge in judges:
                stack.callback(judge.close)
            executor = stack.enter_context(ThreadPoolExecutor(3))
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
                first = p101.founders(sampler, f"P111-{i}")[:6]
                rows.extend(
                    dict(
                        run=f"P111-{i}",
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
                    f"P111-{i}": [
                        schedule(tower, f"P111-{i}-practice-{generation}-{j}", 70, True)
                        for j in range(2)
                    ]
                    for i in range(1, RUNS + 1)
                }
                schedules[str(generation)] = panels
                entries = []
                for row in rows:
                    if not generation:
                        ids = list(range(6))
                    else:
                        ids = p111_ops.advance(sampler, row, generation)
                    entries.append(ids)
                scores = p101.practice(matches, rows, panels, entries)
                for row, ids, score in zip(rows, entries, scores, strict=True):
                    row["rounds"].append(p111_ops.select(row, ids, score, generation))
                atomic(out / f"round-{generation}.json", rows)
            atomic(out / "frozen.json", rows)
            status("held-out")
            panels = {
                f"P111-{i}": [
                    schedule(tower, f"P111-{i}-heldout-{j}", 70, True) for j in range(TESTS)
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
            assert matches.requested == 1344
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
    result: dict = dict(
        plan="P111",
        control="ordinary",
        treatment="memetic",
        method="Matched P70 EA; two local EV-threshold or lead-swap probes versus ordinary offspring; identical strict paired improvement gate; 12 independent run pairs, three updates, two practice and eight held-out streaks; one-stage bootstrap of run means.",
        source="Moscato (1989), On Evolution, Search, Optimization, Genetic Algorithms and Martial Arts: Towards Memetic Algorithms, Caltech report 826.",
        mechanism={
            arm: dict(
                duels=sum(
                    len(stage["duels"]) for r in rows if r["arm"] == arm for stage in r["rounds"]
                ),
                improved=sum(
                    d["improved"]
                    for r in rows
                    if r["arm"] == arm
                    for stage in r["rounds"]
                    for d in stage["duels"]
                ),
            )
            for arm in ARMS
        },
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
    atomic(HERE / "results/p111.json", result)
    lo, hi = summary["interval"]
    text = f"""# P111: memetic local refinement

Memetic minus ordinary held-out mean streak: {summary["mean"]:.2f} wins
(95% bootstrap of paired run means {lo:.2f} to {hi:.2f}).
Ordinary {means["ordinary"]:.2f}; memetic {means["memetic"]:.2f}.
Twelve paired searches, three updates, six entrants, two shared practice
streaks per round and eight fresh held-out streaks; P70 only.
The one-win advancement gate {"passed" if result["advance"] else "did not pass"}.
This pilot is underpowered for small gains; no equivalence claim.

Paired SD {summary["sd"]:.2f}; descriptive MDE {summary["mde"]:.2f};
IQM {summary["iqm"]:.2f}; range {summary["run_range"]}.
Requested {raw["requested"]}; unique {raw["unique"]};
runtime {raw["wall"]:.1f} seconds, three workers, $0.

| Arm | Accepted proposal origins |
| --- | --- |
"""
    for arm, c in counts.items():
        text += f"| {arm} | {c} |\n"
    text += "\nEach update retains three survivors, produces one ordinary P98 child and two matched probes. Memetic probes change the lead or reach an exact EV threshold without reducing other stats. Control probes use ordinary offspring. Both arms compare each probe against its parent on fresh common practice schedules and accept a replacement only after strict improvement. Selection ranks the two duel winners, the third parent and the ordinary child. Full candidates, duel outcomes, schedules and source provenance are archived; entries and rounds are in p111.json.\n\nMotivation: Pablo Moscato (1989), On Evolution, Search, Optimization, Genetic Algorithms and Martial Arts: Towards Memetic Algorithms, Caltech report826. This bounded adaptation does not reproduce that work.\n"
    text += f"\nPractice probe improvements: ordinary {result['mechanism']['ordinary']['improved']}/72; memetic {result['mechanism']['memetic']['improved']}/72. These are descriptive practice counts, not independent held-out evidence. The frozen-record audit checks exact local changes, nondecreasing displayed EV stats, unique survivors and every strict duel decision.\n"
    (HERE / "results/p111.md").write_text(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

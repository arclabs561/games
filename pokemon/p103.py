"""Bounded matched P103 inheritance admission trial."""

import argparse
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np

from pokemon import p98_ops, p101, p101_ops, p103_ops
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.evolution_trace import lineup
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p74_builds import OpenRefinement
from pokemon.p76_analysis import contributions
from pokemon.p76_pool import prepare
from pokemon.p98 import restrict_routes
from pokemon.p101_play import Judge
from pokemon.p101_selection import rank

RUNS, TESTS = 12, 8
ARMS = ("baseline", "dual")


def interval(delta):
    """Resample independent runs and paired attempts within each sampled run."""
    values = np.asarray(delta, dtype=float)
    if values.shape != (RUNS, TESTS):
        raise ValueError("Expected twelve paired runs with eight attempts")
    rng = np.random.default_rng(103)
    runs = rng.integers(RUNS, size=(10000, RUNS))
    attempts = rng.integers(TESTS, size=(10000, RUNS, TESTS))
    sampled = values[runs[:, :, None], attempts].mean(axis=(1, 2))
    means = values.mean(axis=1)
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
    counts = Counter()
    for child in row["candidates"][16:]:
        if child.get("p101_origin") != "offspring":
            counts[child.get("p101_origin", "other")] += 1
            continue
        dual = contributions(child, row["candidates"]) == [0, 1]
        counts["offspring"] += 1
        counts["dual"] += dual
        counts["explicit_copy"] += bool(child["copied_first"])
        if not child["copied_first"]:
            counts["noncopy"] += 1
            counts["noncopy_dual"] += dual
    counts["lineups"] = len({lineup(row["candidates"][i]) for i in row["rounds"][-1]["ids"]})
    return dict(counts)


def run(deps, out):
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Use a fresh output directory; no silent reruns")
    (out / "matches").mkdir()
    root, sim, engine = verified_inputs(deps)
    files = {f: digest(HERE / f) for f in (*p101.SCRIPTS, "p103.py", "p103_ops.py")}
    manifest = dict(
        revision=revision(HERE),
        files=files,
        engine=engine,
        started=start,
        workers=6,
        dollars=0,
        plan_sha256=digest(HERE.parent / "experiments/plans/P103.md"),
    )
    atomic(out / "manifest.json", manifest)

    def status(stage):
        atomic(out / "status.json", dict(stage=stage, seconds=time.time() - start))

    try:
        tower = Streak(root)
        prior = [m for game in schedule(tower, "P103-prior", 70, True) for m in game["rival"]]
        with ExitStack() as stack:
            validator = stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "p18_validate.js"), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            judges = [Judge(deps, prior) for _ in range(6)]
            for judge in judges:
                stack.callback(judge.close)
            executor = stack.enter_context(ThreadPoolExecutor(6))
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
                first = p101.founders(sampler, f"P103-{i}")
                rows.extend(
                    dict(run=f"P103-{i}", index=i, arm=a, candidates=deepcopy(first), rounds=[])
                    for a in ARMS
                )
            schedules = {}
            for generation in range(2):
                status(f"practice-{generation}")
                panels = {
                    f"P103-{i}": [
                        schedule(tower, f"P103-{i}-practice-{generation}-{j}", 70, True)
                        for j in range(2)
                    ]
                    for i in range(1, RUNS + 1)
                }
                schedules[str(generation)] = panels
                entries = []
                for row in rows:
                    if not generation:
                        ids = list(range(16))
                    else:
                        operator = p101_ops if row["arm"] == "baseline" else p103_ops
                        ids = operator.advance(sampler, row, generation)
                    entries.append(ids)
                scores = p101.practice(matches, rows, panels, entries)
                for row, ids, score in zip(rows, entries, scores, strict=True):
                    ordered = rank(ids, score, f"P103-{row['index']}-{generation}-rank")
                    row["rounds"].append(
                        dict(ids=ids, scores=score, winner=ordered[0], ranked=ordered)
                    )
                atomic(out / f"round-{generation}.json", rows)
            atomic(out / "frozen.json", rows)
            status("held-out")
            panels = {
                f"P103-{i}": [
                    schedule(tower, f"P103-{i}-heldout-{j}", 70, True) for j in range(TESTS)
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
        plan="P103",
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
    atomic(HERE / "results/p103.json", result)
    lo, hi = summary["interval"]
    text = f"""# P103: surviving inheritance

The dual-parent admission filter changed held-out mean streak length by
{summary["mean"]:.2f} wins (95% paired hierarchical bootstrap {lo:.2f} to {hi:.2f}).
Baseline: {means["baseline"]:.2f}; filter: {means["dual"]:.2f}. Twelve independent
paired searches, eight fresh held-out streaks each; P70 only, one generation.
The preregistered advancement gate {"passed" if result["advance"] else "did not pass"}.
This small study cannot establish equivalence or predict a full P101 search.

Run SD: {summary["sd"]:.2f}; achieved descriptive MDE: {summary["mde"]:.2f} wins.
Paired interquartile mean: {summary["iqm"]:.2f}; run range: {summary["run_range"]}.
Requested attempts: {raw["requested"]}; unique executions: {raw["unique"]}.
Runtime: {raw["wall"]:.1f} seconds, six workers, $0.

| Arm | Offspring | Dual | Noncopy | Noncopy dual | Explicit copies | Fresh | Fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for arm, c in counts.items():
        text += (
            "| "
            + arm
            + " | "
            + " | ".join(
                str(c.get(k, 0))
                for k in (
                    "offspring",
                    "dual",
                    "noncopy",
                    "noncopy_dual",
                    "explicit_copy",
                    "immigrant",
                    "fallback",
                )
            )
            + " |\n"
        )
    text += "\nFresh draws and explicit single-parent edits are exempt. Counts describe accepted\nchildren after repair, not proposal probabilities. Rejections and per-run paired\nstreaks are in p103.json. The filter changes retries and thus later proposals;\nthis is an admission-policy comparison. Selection used two complete practice\nstreaks per entrant without P101 adaptive retests. All held-out schedules were\nfresh and shared within pairs, with no held-out tuning.\n"
    (HERE / "results/p103.md").write_text(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

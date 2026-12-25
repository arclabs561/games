"""Bounded matched P116 quality-diversity trial."""

import argparse
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np

from pokemon import p98_ops, p101, p116_ops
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

RUNS, TESTS = 12, 2
ARMS = ("global", "map_elites")


def interval(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (RUNS,):
        raise ValueError("Expected twelve independent paired run differences")
    rng = np.random.default_rng(116)
    boot = values[rng.integers(RUNS, size=(10000, RUNS))].mean(axis=1)
    return dict(
        mean=float(values.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        sd=float(values.std(ddof=1)),
        mde=2.8 * float(values.std(ddof=1)) / RUNS**0.5,
        runs=values.tolist(),
        run_range=[float(values.min()), float(values.max())],
        iqm=float(np.sort(values)[3:9].mean()),
    )


def report(raw):
    rows = raw["rows"]
    if len(rows) != 24 or {(r["index"], r["arm"]) for r in rows} != {
        (i, a) for i in range(1, 13) for a in ARMS
    }:
        raise ValueError("Incomplete independent searches")
    by = {(r["index"], r["arm"]): r["metrics"] for r in rows}
    comparisons = {
        metric: interval(
            [by[i, "map_elites"][metric] - by[i, "global"][metric] for i in range(1, 13)]
        )
        for metric in ("qd", "coverage", "occupied_quality", "repertoire_quality", "best")
    }
    result: dict = dict(
        primary=comparisons["qd"],
        secondary={k: v for k, v in comparisons.items() if k != "qd"},
        arms={
            arm: {
                metric: float(np.mean([by[i, arm][metric] for i in range(1, 13)]))
                for metric in comparisons
            }
            for arm in ARMS
        },
        samples=dict(
            paired_runs=12,
            candidates_per_arm_run=24,
            practice_attempts_per_candidate=2,
            heldout_attempts_per_retained=2,
            requested=raw["requested"],
            unique=raw["unique"],
        ),
        rows=rows,
        revision=raw["revision"],
        files=raw["files"],
        wall=raw["wall"],
        first_group_seconds=raw["first_group_seconds"],
        dollars=0,
    )
    result["advance"] = result["primary"]["mean"] > 1 and result["primary"]["interval"][0] > 0
    atomic(HERE / "results/p116.json", result)
    q = result["primary"]
    lines = [
        "# P116: a fixed four-cell strategy archive",
        "",
        f"MAP-Elites minus global retention: {q['mean']:.3f} held-out wins per fixed cell (95% paired run-cluster interval {q['interval'][0]:.3f} to {q['interval'][1]:.3f}).",
        "",
        "The primary score divides by all four predefined cells, with zero for an empty cell. It combines coverage and quality. Recovery and boosting moves define structural strategy proxies, not observed behavioral diversity.",
        "",
        "| Metric | Global | MAP-Elites |",
        "|---|---:|---:|",
    ]
    for metric in comparisons:
        lines.append(
            f"| {metric} | {result['arms']['global'][metric]:.3f} | {result['arms']['map_elites'][metric]:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Twelve independent paired searches; 24 candidates per arm and run, two practice streaks each, two held-out streaks per retained team. Requested {raw['requested']} streaks; {raw['unique']} unique complete inputs. Three workers, $0, {raw['wall']:.1f} seconds. First group: {raw['first_group_seconds']:.1f} seconds including setup.",
            "",
            f"Paired primary SD {q['sd']:.3f}; descriptive MDE {q['mde']:.3f}. The pilot was declared underpowered for a one-win benefit. "
            + (
                "The preregistered advance criterion was met."
                if result["advance"]
                else "The preregistered advance criterion was not met; this is not evidence of equivalence."
            ),
            "",
            "All repertoire and best-team choices were frozen using practice scores. No held-out maximum was used. Secondary metrics are descriptive; numeric paired differences and intervals are in p116.json. Cells are not evidence that their teams actually execute recovery or boosting, and two offspring batches do not establish long-run optimization quality.",
            "",
            "Protocol: [P116](../../experiments/plans/P116.md). Method: [Mouret and Clune (2015)](https://arxiv.org/abs/1504.04909). Source revision: `"
            + raw["revision"]
            + "`.",
            "",
        ]
    )
    (HERE / "results/p116.md").write_text("\n".join(lines))
    return result


def run(deps, out):
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Use a fresh output directory; no silent reruns")
    (out / "matches").mkdir()
    root, sim, engine = verified_inputs(deps)
    files = {
        f: digest(HERE / f) for f in (*p101.SCRIPTS, "p116.py", "p116_ops.py", "team_genome.py")
    }
    manifest = dict(
        revision=revision(HERE),
        files=files,
        engine=engine,
        started=start,
        workers=3,
        dollars=0,
        plan_sha256=digest(HERE.parent / "experiments/plans/P116.md"),
    )
    atomic(out / "manifest.json", manifest)

    def status(stage):
        atomic(out / "status.json", dict(stage=stage, seconds=time.time() - start))

    try:
        tower = Streak(root)
        prior = [m for game in schedule(tower, "P116-prior", 70, True) for m in game["rival"]]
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
            rows, schedules = [], {}
            first_group_seconds = None
            for i in range(1, RUNS + 1):
                tag = f"P116-{i}"
                status(f"founders-{i}")
                first = p101.founders(sampler, tag)[:8]
                pair: list[dict] = [
                    dict(
                        run=tag,
                        index=i,
                        arm=a,
                        candidates=deepcopy(first),
                        archive=[],
                        scores={},
                        history=[],
                    )
                    for a in ARMS
                ]
                panels = {tag: [schedule(tower, f"{tag}-practice-{j}", 70, True) for j in range(2)]}
                schedules[tag] = dict(practice=panels[tag])
                for g in range(3):
                    status(f"practice-{i}-{g}")
                    entries = [
                        list(range(8)) if g == 0 else p116_ops.offspring(sampler, row, g)
                        for row in pair
                    ]
                    scored = p101.practice(matches, pair, panels, entries)
                    for row, ids, scores in zip(pair, entries, scored, strict=True):
                        row["scores"].update(scores)
                        row["archive"] = p116_ops.retain(
                            row["archive"] + ids, row["candidates"], row["scores"], row["arm"], tag
                        )
                        row["history"].append(row["archive"].copy())
                    atomic(out / f"practice-{i}-{g}.json", pair)
                for row in pair:
                    row["frozen"] = p116_ops.freeze(row)
                atomic(out / f"frozen-{i}.json", pair)
                status(f"heldout-{i}")
                test = {
                    tag: [schedule(tower, f"{tag}-heldout-{j}", 70, True) for j in range(TESTS)]
                }
                schedules[tag]["heldout"] = test[tag]
                atomic(out / "schedules.json", schedules)
                scored = p101.practice(matches, pair, test, [r["frozen"]["padded"] for r in pair])
                for row, scores in zip(pair, scored, strict=True):
                    rows.append(
                        dict(
                            index=i,
                            arm=row["arm"],
                            frozen=row["frozen"],
                            test=scores,
                            metrics=p116_ops.metrics(row["frozen"], scores),
                            fallbacks=sum(c.get("fallback", False) for c in row["candidates"][8:]),
                            cells=[p116_ops.cell(c) for c in row["candidates"]],
                        )
                    )
                if i == 1:
                    first_group_seconds = time.time() - start
                atomic(
                    out / "progress.json",
                    dict(
                        completed_groups=i,
                        first_group_seconds=first_group_seconds,
                        requested=matches.requested,
                    ),
                )
            assert matches.requested == 1344
            assert all(digest(HERE / f) == h for f, h in files.items())
            raw = dict(
                **manifest,
                rows=rows,
                requested=matches.requested,
                unique=len(matches.jobs),
                wall=time.time() - start,
                first_group_seconds=first_group_seconds,
            )
            atomic(out / "raw.json", raw)
            report(raw)
            status("complete")
    except BaseException:
        status("interrupted")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.deps, args.out)

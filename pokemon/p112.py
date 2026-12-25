"""Matched bounded continuous EV search with fresh held-out P70 Tower attempts."""

import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np

from pokemon import p101, p102
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p101_play import Judge
from pokemon.p101_selection import rank
from pokemon.p112_ops import Search, decode

RUNS, TESTS = 12, 4
ARMS = ("cma", "snes", "iid")


def estimate(values):
    x = np.asarray(values, dtype=float)
    if x.shape != (RUNS,):
        raise ValueError("Expected twelve group means")
    rng = np.random.default_rng(112)
    boot = x[rng.integers(RUNS, size=(10000, RUNS))].mean(axis=1)
    return dict(
        mean=float(x.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        sd=float(x.std(ddof=1)),
        mde=float(2.8 * x.std(ddof=1) / RUNS**0.5),
        runs=x.tolist(),
        run_range=[float(x.min()), float(x.max())],
        iqm=float(np.sort(x)[3:9].mean()),
    )


def summarize(rows):
    values = {
        arm: np.array([r["heldout"] for r in rows if r["arm"] == arm], dtype=float).mean(axis=1)
        for arm in ARMS
    }
    return dict(
        arms={a: float(x.mean()) for a, x in values.items()},
        per_method={a: estimate(x) for a, x in values.items()},
        primary=estimate(values["cma"] - values["iid"]),
        secondary={
            "snes_minus_iid": estimate(values["snes"] - values["iid"]),
            "cma_minus_snes": estimate(values["cma"] - values["snes"]),
        },
    )


def report(raw):
    result: dict = dict(
        raw, **summarize(raw["rows"]), runs=RUNS, tests=TESTS, plan="P112", status="complete"
    )
    result["limitations"] = [
        "IID is a fixed-distribution generational control: only its final six draws can be selected. It is not best-of-18 random search; earlier iid evaluations are unused for selection.",
        "Only three generations and four held-out attempts per group; underpowered for one-win gains.",
        "Small in-tree positive-weight CMA and separable NES implementations, not validated reference packages.",
        "One member's constrained 508-EV allocation in a fixed P101 empirical team field; no acquisition or global optimality claim.",
    ]
    result["baseline"] = "memoryless_final_generation_iid"
    p = result["primary"]
    result["advance"] = p["mean"] > 1 and p["interval"][0] > 0
    atomic(HERE / "results/p112.json", result)
    text = f"""# P112: continuous EV search pilot

CMA minus independent draws: {p["mean"]:.2f} held-out wins per attempt
(95% paired-group bootstrap interval {p["interval"][0]:.2f} to {p["interval"][1]:.2f}).
The one-win advancement gate {"passed" if result["advance"] else "did not pass"}.
Twelve matched groups, three generations of six candidates, two practice
attempts each, four fresh held-out attempts per selected candidate; P70 only.

| Method | Held-out mean streak |
| --- | ---: |
"""
    for a, m in result["arms"].items():
        text += f"| {a} | {m:.2f} |\n"
    text += f"""
Paired SD {p["sd"]:.2f}; descriptive MDE {p["mde"]:.2f}; IQM {p["iqm"]:.2f}.
Requested {raw["requested"]} attempts, {raw["unique"]} unique full inputs,
{raw["wall"]:.1f} seconds, three local workers, $0.

This is a small in-tree positive-weight CMA-ES and separable NES pilot,
not a validated reference optimizer comparison. Six logits map to capped
508-EV allocations on one fixed member. Each group starts from a sampled
P101 team. All other traits stay fixed. No acquisition or optimality claim.
IID is a memoryless generational control: only its final six proposals can
win selection. Earlier iid evaluations do not inform that choice. This is
not a comparison against best-of-18 random search, despite equal requested
budgets. It cannot establish superiority over an efficient random-search baseline.

Three generations are a severe optimization limit; four held-out attempts
per group are noisy. The design was underpowered for a one-win difference;
null intervals do not establish equivalence. Secondary comparisons and
all individual runs appear in p112.json, with pointwise intervals.

References: [CMA-ES tutorial](https://arxiv.org/abs/1604.00772) and
[Natural Evolution Strategies](https://jmlr.org/papers/v15/wierstra14a.html).
Run and reproduction details are in [P112](../../experiments/plans/P112.md).
"""
    (HERE / "results/p112.md").write_text(text)
    return result


def run(deps, out):
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Use a fresh output folder")
    (out / "matches").mkdir()
    root, _, engine = verified_inputs(deps)
    files = {
        f: digest(HERE / f)
        for f in (*p101.SCRIPTS, "p102.py", "p112.py", "p112_ops.py", "results/p101.json")
    }
    manifest = dict(
        revision=revision(HERE),
        files=files,
        engine=engine,
        started=started,
        dollars=0,
        workers=3,
        plan_sha256=digest(HERE.parent / "experiments/plans/P112.md"),
    )
    atomic(out / "manifest.json", manifest)

    def status(stage):
        atomic(out / "status.json", dict(stage=stage, seconds=time.time() - started))

    try:
        tower = Streak(root)
        slots = p102.field()
        rows: list[dict] = []
        optimizers = []
        for i in range(RUNS):
            rng = random.Random(f"P112-group-{i}")
            source = rng.choice(slots)
            member = rng.randrange(3)
            for arm in ARMS:
                rows.append(
                    dict(
                        run=f"P112-{i}",
                        group=i,
                        arm=arm,
                        source=source,
                        member=member,
                        candidates=[],
                        rounds=[],
                    )
                )
                optimizers.append(Search(arm))
        prior = [m for g in schedule(tower, "P112-prior", 70, True) for m in g["rival"]]
        schedules = {}
        with ExitStack() as stack:
            judges = [Judge(deps, prior) for _ in range(3)]
            for judge in judges:
                stack.callback(judge.close)
            executor = stack.enter_context(ThreadPoolExecutor(3))
            guard = Guard([j.process for j in judges], out, 1200 - (time.time() - started))
            stack.callback(guard.close)
            matches = p101.Matches(
                out / "matches", guard, judges, executor, p101.fingerprint([files, engine])
            )
            for gen in range(3):
                status(f"practice-{gen}")
                panels = {
                    f"P112-{i}": [
                        schedule(tower, f"P112-{i}-practice-{gen}-{j}", 70, True) for j in range(2)
                    ]
                    for i in range(RUNS)
                }
                schedules[str(gen)] = panels
                ids = []
                innovations = []
                points = []
                for row, opt in zip(rows, optimizers, strict=True):
                    entropy = random.Random(f"P112-proposals-{row['group']}-{gen}").getrandbits(64)
                    z = np.random.default_rng(entropy).normal(size=(6, 6))
                    x = opt.propose(z)
                    innovations.append(z)
                    points.append(x)
                    selected = []
                    for logits in x:
                        team = deepcopy(row["source"]["team"])
                        team[row["member"]]["evs"] = decode(logits)
                        selected.append(len(row["candidates"]))
                        row["candidates"].append(dict(team=team, logits=logits.tolist()))
                    ids.append(selected)
                scores = p101.practice(matches, rows, panels, ids)
                for row, opt, selected, score, x, z in zip(
                    rows, optimizers, ids, scores, points, innovations, strict=True
                ):
                    ordered = rank(selected, score, f"P112-rank-{row['group']}-{gen}")
                    order = [selected.index(k) for k in ordered]
                    before = opt.state()
                    opt.update(x, z, order)
                    row["rounds"].append(
                        dict(
                            ids=selected,
                            scores=score,
                            ranked=ordered,
                            winner=ordered[0],
                            before=before,
                            after=opt.state(),
                        )
                    )
                atomic(out / f"round-{gen}.json", rows)
            atomic(out / "frozen.json", rows)
            status("heldout")
            panels = {
                f"P112-{i}": [
                    schedule(tower, f"P112-{i}-heldout-{j}", 70, True) for j in range(TESTS)
                ]
                for i in range(RUNS)
            }
            schedules["heldout"] = panels
            atomic(out / "schedules.json", schedules)
            scores = p101.practice(
                matches, rows, panels, [[r["rounds"][-1]["winner"]] for r in rows]
            )
            for row, score in zip(rows, scores, strict=True):
                row["heldout"] = next(iter(score.values()))
            if matches.requested != 1440 or any(digest(HERE / f) != h for f, h in files.items()):
                raise ValueError("Budget or source drift")
            raw = dict(
                **manifest,
                rows=rows,
                requested=matches.requested,
                unique=len(matches.jobs),
                wall=time.time() - started,
            )
            atomic(out / "raw.json", raw)
            report(raw)
            status("complete")
    except BaseException:
        status("interrupted")
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

"""Paired fixed-team pilot of constrained rule-list genetic programming."""

import argparse
import json
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Queue

import numpy as np

from pokemon import p74
from pokemon import p115_ops as gp
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p69_analysis import identity
from pokemon.p101 import fingerprint

RUNS = 12


def won(record):
    return record["winner"] == "p1" and not record["capped"]


def behavior(a, b):
    """Compare commands only before the first divergent joint decision."""
    left, right = a["commands"], b["commands"]
    shared = 0
    for x, y in zip(left, right, strict=False):
        if x != y:
            return dict(
                shared_joint_prefix=shared,
                first_shared_p1_difference=x[0] != y[0],
                first_command_difference=left[0][0] != right[0][0],
                sequence_difference=[v[0] for v in left] != [v[0] for v in right],
            )
        shared += 1
    return dict(
        shared_joint_prefix=shared,
        first_shared_p1_difference=False,
        first_command_difference=left[0][0] != right[0][0],
        sequence_difference=[v[0] for v in left] != [v[0] for v in right],
    )


def summarize(rows):
    values = np.asarray([(sum(r["evolved"]) - sum(r["fixed"])) / 70 for r in rows])
    if len(values) != RUNS:
        raise ValueError("Expected twelve paired runs")
    sampled = values[np.random.default_rng(115).integers(RUNS, size=(10000, RUNS))].mean(axis=1)
    ci = np.quantile(sampled, [0.025, 0.975]).tolist()
    return dict(
        mean=float(values.mean()),
        interval=ci,
        runs=values.tolist(),
        sd=float(values.std(ddof=1)),
        mde=2.8 * float(values.std(ddof=1)) / RUNS**0.5,
        iqm=float(np.sort(values)[3:9].mean()),
        run_range=[float(values.min()), float(values.max())],
        advance=bool(values.mean() > 0.03 and ci[0] > 0),
    )


def run(deps, out):
    started = time.time()
    out.mkdir(parents=True)
    (out / "matches").mkdir()
    root, sim, engine = verified_inputs(deps)
    files = {
        f: digest(HERE / f)
        for f in {*p74.SOURCES, "p115.py", "p115_ops.py", "emerald_worker.js", "results/p101.json"}
    }
    manifest = dict(
        revision=revision(HERE),
        files=files,
        engine=engine,
        started=started,
        plan_sha256=digest(HERE.parent / "experiments/plans/P115.md"),
    )
    atomic(out / "manifest.json", manifest)

    def status(stage):
        atomic(out / "status.json", dict(stage=stage, seconds=time.time() - started))

    try:
        data = json.loads((HERE / "results/p101.json").read_text())
        unique = {}
        for row in data["rows"]:
            if row["arm"] == "refined":
                for entry in row["entries"]:
                    unique.setdefault(identity(entry["team"]), entry["team"])
        teams = random.Random("P115-teams").sample([unique[k] for k in sorted(unique)], RUNS)
        rows: list[dict] = []
        for i, team in enumerate(teams):
            rng = random.Random(f"P115-{i}-founders")
            programs = [[]]
            while len(programs) < 8:
                p = gp.fresh(rng)
                if gp.key(p) not in {gp.key(v) for v in programs}:
                    programs.append(p)
            rows.append(dict(run=i, team=team, programs=programs, generations=[], births=[]))
        tower = Streak(root)
        schedules = {}
        with ExitStack() as stack:
            workers = [
                stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / "emerald_worker.js"), str(sim), str(root)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                for _ in range(3)
            ]
            executor = stack.enter_context(ThreadPoolExecutor(3))
            guard = Guard(workers, out, 1200 - (time.time() - started))
            stack.callback(guard.close)
            assert ask(workers[0], dict(check=teams)) == RUNS
            available = Queue()
            for w in workers:
                available.put(w)
            requested = 0
            executions = {}

            def batch(jobs):
                nonlocal requested
                requested += sum(len(panel) for team, program, panel in jobs)
                if requested > 5712:
                    raise ValueError("Battle budget exceeded")

                def play(job):
                    team, program, panel = job
                    gp.validate(program)
                    key = fingerprint([files, engine, team, program, panel])
                    path = out / "matches" / f"{key}.json"
                    if path.exists():
                        saved = json.loads(path.read_text())
                        assert saved["sha256"] == fingerprint(saved["records"])
                        return saved["records"]
                    guard.check()
                    worker = available.get()
                    try:
                        records = ask(
                            worker,
                            dict(
                                games=[
                                    dict(
                                        g,
                                        team=team,
                                        program=program,
                                        frontier=True,
                                        buildAware=True,
                                    )
                                    for g in panel
                                ]
                            ),
                        )
                        if len(records) != len(panel):
                            raise ValueError("Missing battle outcomes")
                        atomic(path, dict(records=records, sha256=fingerprint(records)))
                        executions[key] = len(panel)
                        return records
                    finally:
                        available.put(worker)

                # Deduplicate identical full inputs before concurrent execution.
                jobs_by_key = {fingerprint(job): job for job in jobs}
                results = dict(
                    zip(jobs_by_key, executor.map(play, jobs_by_key.values()), strict=True)
                )
                guard.check()
                return [results[fingerprint(job)] for job in jobs]

            for generation in range(3):
                status(f"practice-{generation}")
                panels = [
                    schedule(tower, f"P115-{i}-practice-{generation}", 70, True)[::5]
                    for i in range(RUNS)
                ]
                schedules[f"practice-{generation}"] = panels
                jobs = [
                    (r["team"], p, panels[i]) for i, r in enumerate(rows) for p in r["programs"]
                ]
                values = iter(batch(jobs))
                for row in rows:
                    scores = [sum(map(won, next(values))) for _ in range(8)]
                    ordered = gp.ranking(row["programs"], scores)
                    row["generations"].append(
                        dict(programs=row["programs"], scores=scores, ranked=ordered)
                    )
                    if generation < 2:
                        programs, births = gp.advance(
                            row["programs"],
                            scores,
                            random.Random(f"P115-{row['run']}-breed-{generation}"),
                        )
                        row["programs"] = programs
                        row["births"].append(births)
                    else:
                        row["selected"] = row["programs"][ordered[0]]
                assert next(values, None) is None
                atomic(out / f"generation-{generation}.json", rows)
            atomic(out / "frozen.json", rows)
            status("held-out")
            panels = [schedule(tower, f"P115-{i}-heldout", 70, True) for i in range(RUNS)]
            schedules["test"] = panels
            atomic(out / "schedules.json", schedules)
            values = iter(
                batch(
                    [
                        (r["team"], p, panels[i])
                        for i, r in enumerate(rows)
                        for p in ([], r["selected"])
                    ]
                )
            )
            results = []
            for row in rows:
                fixed, evolved = next(values), next(values)
                actions = [behavior(a, b) for a, b in zip(fixed, evolved, strict=True)]
                results.append(
                    dict(
                        run=row["run"],
                        program=row["selected"],
                        rules=len(row["selected"]),
                        unique_rules=len({tuple(r) for r in row["selected"]}),
                        fixed=[int(won(x)) for x in fixed],
                        evolved=[int(won(x)) for x in evolved],
                        capped=dict(
                            fixed=sum(x["capped"] for x in fixed),
                            evolved=sum(x["capped"] for x in evolved),
                        ),
                        actions={k: sum(v[k] for v in actions) for k in actions[0]},
                        births=row["births"],
                    )
                )
            assert next(values, None) is None and requested == 5712
            assert all(digest(HERE / f) == h for f, h in files.items())
            raw = dict(
                **manifest,
                rows=results,
                requested=requested,
                executed=sum(executions.values()),
                batches=len(executions),
                wall=time.time() - started,
            )
            atomic(out / "raw.json", raw)
            report(raw)
            status("complete")
    except BaseException:
        status("interrupted")
        raise


def report(raw):
    rows = raw["rows"]
    primary = summarize(rows)
    arms = {a: sum(sum(r[a]) for r in rows) / (RUNS * 70) for a in ("fixed", "evolved")}
    actions = {k: sum(r["actions"][k] for r in rows) for k in rows[0]["actions"]}
    births = [b for r in rows for generation in r["births"] for b in generation]
    origins = Counter(b["origin"] for b in births)
    counts = dict(
        origins,
        dual_offspring=sum(b["dual"] for b in births),
        births=len(births),
        nonempty_winners=sum(bool(r["program"]) for r in rows),
        rules=[r["rules"] for r in rows],
        test_battles_per_arm=RUNS * 70,
        actions=actions,
    )
    result = dict(
        plan="P115",
        status="complete",
        arms=arms,
        primary=primary,
        runs=RUNS,
        counts=counts,
        rows=rows,
        requested=raw["requested"],
        executed=raw["executed"],
        wall=raw["wall"],
        revision=raw["revision"],
        files=raw["files"],
        engine=raw["engine"],
        dollars=0,
    )
    atomic(HERE / "results/p115.json", result)
    lo, hi = primary["interval"]
    text = f"""# P115: bounded genetic programming for battle rules

Evolved rules changed held-out healthy-battle win rate by {100 * primary["mean"]:.2f}
percentage points (95% paired-run bootstrap {100 * lo:.2f} to {100 * hi:.2f}).
Fixed policy: {100 * arms["fixed"]:.2f}%; evolved: {100 * arms["evolved"]:.2f}%.
The preregistered advancement gate {"passed" if primary["advance"] else "did not pass"}.
Twelve fixed-team runs each tested both policies against 70 fresh opponents.
This does not establish performance on new teams or complete Tower streaks.

The interpreter accepts at most three condition/action rules and falls back to
the same build-aware Emerald policy. Three generations of eight programs used
14 common healthy practice battles each. The selected program was frozen before
test. Historical P101 teams were sampled without replacement; only training
randomness and opponents are fresh. No generated source code was executed.

Accepted offspring: {counts["births"]}; genuine surviving dual-rule mating:
{counts["dual_offspring"]}; explicit fresh immigrants: {origins.get("immigrant", 0)}.
Nonempty selected policies: {counts["nonempty_winners"]}/12; rule counts: {counts["rules"]}.
Across 840 paired held-out battles, first commands differed in
{actions["first_command_difference"]}, and p1 commands differed at the first
shared-state divergence in {actions["first_shared_p1_difference"]}.
Full p1 action sequences differed in {actions["sequence_difference"]} battles;
these later trajectory differences are not same-state causal comparisons.

Run SD: {100 * primary["sd"]:.2f} percentage points; descriptive achieved MDE:
{100 * primary["mde"]:.2f}. The pilot was underpowered for small gains; a null is
not evidence of equivalence. Requested battles: {raw["requested"]}; actually
simulated: {raw["executed"]}; runtime: {raw["wall"]:.1f}s, three workers, $0.

This constrained linear GP extends P74's rule-list method. Motivation only:
[John R. Koza, Genetic Programming (MIT Press, 1992)](https://mitpress.mit.edu/9780262111706/genetic-programming/).
See [plan](../../experiments/plans/P115.md) and [numeric results](p115.json).
"""
    (HERE / "results/p115.md").write_text(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

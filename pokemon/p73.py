"""Compare wide and deep populations at equal distinct-build budgets."""

import argparse
import copy
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue

import numpy as np

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p69 import FILES as PRIOR_FILES
from pokemon.p69_analysis import identity
from pokemon.p69_builds import ITEMS, leaders
from pokemon.p71_analysis import contrast
from pokemon.p71_builds import shortlist, winners
from pokemon.p72_builds import WideRefinement, inheritance, tournament
from pokemon.scale_audit import verify

FILES = (
    *PRIOR_FILES,
    "p71.py",
    "p71_builds.py",
    "p69_analysis.py",
    "policy_v2.js",
    "emerald_probe.py",
    "emerald_eligibility.py",
)


def exact(team):
    """Preserve move order because policy tie breaking observes action order."""
    return json.dumps(team, sort_keys=True, separators=(",", ":"))


class NarrowRefinement(WideRefinement):
    width = 4

    def populate(self, row, stage):
        builds = row["builds"]
        first = len(builds)
        seen = {identity(b["team"]) for b in builds}
        if stage == 0:
            rng = random.Random(f"P72-{row['i']}-shared")
            parents = [0]
            population = [0]
        else:
            previous = row["populations"]["evolved"][-1]
            rng = random.Random(f"P72-{row['i']}-{stage}-evolved")
            population = [leaders(builds, previous)[0]]
        for _ in range(3):
            draws = []
            if stage:
                a = tournament(rng, builds, previous, draws=draws)
                parents = [a, tournament(rng, builds, previous, a, draws)]
            child = self.fresh(rng, builds, parents, seen)
            child["inherited_differences"] = inheritance(child, builds)
            child["tournaments"] = draws
            population.append(len(builds))
            builds.append(child)
        row.setdefault("populations", {}).setdefault("evolved", []).append(population)
        return list(range(0 if stage == 0 else first, len(builds)))


def cached(reference, panel):
    result = {}
    for i, b in enumerate(reference["builds"]):
        values = b["rank"] if panel == "screen" else reference[panel].get(str(i))
        if values is not None:
            result[exact(b["team"])] = values
    return result


def learning(row):
    ids = list(dict.fromkeys(i for pop in row["populations"]["evolved"] for i in pop))
    return {
        str(n): (
            max(sum(row["builds"][i]["rank"]) for i in ids[:n]) - sum(row["builds"][0]["rank"])
        )
        / 2
        for n in (16, 31, 46, 61)
    }


def run(deps, out, reference, workers_count=14):
    timeout, max_starts = 2400, 32550
    verify(1 <= workers_count <= 64, "Workers must be between 1 and 64")
    out.mkdir()
    start = time.monotonic()
    try:
        root, sim, compiled = verified_inputs(deps)
        source = read(HERE / "results/p67.json")
        ref = read(reference / "raw.json")
        verify(
            ref["study"] == "P72" and ref["compiled"] == compiled and len(ref["rows"]) == 210,
            "Reference mismatch",
        )
        verify(
            all(digest(HERE / f) == h for f, h in ref["files"].items()), "Reference source drift"
        )
        verify(source["engine"] == compiled and len(source["teams"]) == 210, "P67 drift")
        hashes = {
            f: digest(HERE / f) for f in (*FILES, "p72_builds.py", "p73.py", "p71_analysis.py")
        }
        manifest = dict(
            revision=revision(HERE),
            files=hashes,
            compiled=compiled,
            items=ITEMS,
            study="P73",
            reference_sha=digest(reference / "raw.json"),
            workers=workers_count,
            timeout=timeout,
            max_starts=max_starts,
        )
        timings = {}
        atomic(out / "manifest.json", manifest)
        from pokemon.emerald_probe import schedule
        from pokemon.emerald_streak import Streak

        tower = Streak(root)
        with ExitStack() as stack:

            def node(worker):
                return stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / worker), str(sim), str(root)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )

            verifier = node("p18_validate.js")
            sampler = NarrowRefinement(root, verifier, source["species_pool"])
            rows: list[dict] = [
                dict(i=i, builds=[copy.deepcopy(ref["rows"][i]["builds"][0])], counts={})
                for i, t in enumerate(source["teams"])
            ]
            workers = [node("emerald_worker.js") for _ in range(workers_count)]
            executor = stack.enter_context(ThreadPoolExecutor(workers_count))
            guard = Guard([verifier, *workers], out, max(1, timeout - (time.monotonic() - start)))
            stack.callback(guard.close)

            def panel(label, n):
                schedules = read(reference / f"{label}-panel.json")
                verify(
                    schedules == [schedule(tower, f"P72-{label}-{i}", 70, True) for i in range(n)],
                    "Reference panel differs",
                )
                atomic(out / f"{label}-panel.json", schedules)
                for proc in workers:
                    verify(ask(proc, dict(schedules=schedules)) == n, "Panel size")

            screen_cache = [cached(r, "screen") for r in ref["rows"]]

            def evaluate(stage, candidates, n):
                phase_start = time.monotonic()
                pending = Queue()
                for i in range(len(rows)):
                    pending.put(i)
                atomic(
                    out / "status.json",
                    dict(stage=stage, elapsed=time.monotonic() - start, rejected=sampler.rejected),
                )

                def batch(k):
                    proc = workers[k]
                    while True:
                        try:
                            i = pending.get_nowait()
                        except Empty:
                            return
                        guard.check()
                        row = rows[i]
                        ids = list(dict.fromkeys(candidates[i]))
                        reuse = (
                            screen_cache[i]
                            if stage.startswith("round")
                            else cached(ref["rows"][i], stage)
                        )
                        missing = [j for j in ids if exact(row["builds"][j]["team"]) not in reuse]
                        teams = [row["builds"][j]["team"] for j in missing]
                        fresh = (
                            ask(proc, dict(evaluateTeams=teams, buildAware=True)) if teams else []
                        )
                        verify(len(fresh) == len(missing), "Fresh batch size")
                        records = dict(zip(missing, fresh, strict=True))
                        for j in ids:
                            if j not in records:
                                values = reuse[exact(row["builds"][j]["team"])]
                                records[j] = dict(
                                    lengths=values,
                                    games=sum(min(70, v + 1) for v in values),
                                    caps=0,
                                )
                        results = [records[j] for j in ids]
                        verify(len(results) == len(ids), "Batch size")
                        lengths = {}
                        for j, record in zip(ids, results, strict=True):
                            values = record["lengths"]
                            verify(
                                len(values) == n
                                and sum(min(70, v + 1) for v in values) == record["games"],
                                "First loss",
                            )
                            if stage.startswith("round"):
                                row["builds"][j]["rank"] = values
                            else:
                                lengths[str(j)] = values
                        if lengths:
                            row[stage] = lengths
                        row["counts"][stage] = {
                            key: sum(r[key] for r in fresh) for key in ("games", "caps")
                        }
                        row["counts"][stage]["starts"] = len(teams) * n
                        row["counts"][stage]["reused_starts"] = (len(ids) - len(teams)) * n
                        atomic(out / f"row-{i}.json", row)

                list(executor.map(batch, range(workers_count)))
                timings[stage] = time.monotonic() - phase_start
                atomic(out / "timings.json", timings)
                guard.check()
                atomic(out / f"{stage}.json", rows)

            panel("screen", 2)
            for g in range(20):
                ids = [sampler.populate(r, g) for r in rows]
                evaluate(f"round-{g}", ids, 2)
            shortlists = [sorted({i for ids in shortlist(r).values() for i in ids}) for r in rows]
            panel("select", 3)
            evaluate("select", shortlists, 3)
            for r in rows:
                r["winners"] = winners(r)
            atomic(out / "frozen.json", rows)
            panel("test", 12)
            evaluate("test", [sorted({0, *r["winners"].values()}) for r in rows], 12)
        verify(all(digest(HERE / k) == v for k, v in hashes.items()), "Source drift")
        totals = {
            key: sum(v[key] for r in rows for v in r["counts"].values())
            for key in ("games", "caps", "starts", "reused_starts")
        }
        verify(totals["starts"] <= max_starts and totals["games"] <= 70 * max_starts, "Budget")
        verify(
            totals["starts"] + totals["reused_starts"]
            == 210 * (122 + 9) + 12 * sum(len(r["test"]) for r in rows),
            "Cache accounting",
        )
        record = dict(
            **manifest,
            **totals,
            rows=rows,
            timings=timings,
            rejected=dict(sampler.rejected),
            seconds=time.monotonic() - start,
        )
        differences = np.mean(
            [
                np.array(r["test"][str(r["winners"]["evolved"])])
                - np.array(w["test"][str(w["winners"]["evolved"])])
                for r, w in zip(rows, ref["rows"], strict=True)
            ],
            axis=0,
        )
        record["summary"] = dict(
            wide_minus_narrow=contrast(-differences),
            learning_narrow=[learning(r) for r in rows],
            learning_wide=[learning(r) for r in ref["rows"]],
        )
        atomic(out / "raw.json", record)
        atomic(out / "summary.json", record["summary"])
        atomic(out / "status.json", dict(phase="complete", seconds=record["seconds"], **totals))
    except BaseException as error:
        atomic(out / "status.json", dict(phase="failed", reason=str(error)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=14)
    args = cli.parse_args()
    run(args.deps, args.out, args.reference, args.workers)

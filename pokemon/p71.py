"""Compare small edits to fixed presets against recombination and local mutation."""

import argparse
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p69 import FILES as PRIOR_FILES
from pokemon.p69_builds import ITEMS
from pokemon.p71_builds import Refinement, shortlist, winners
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


def run(
    deps,
    out,
    *,
    sampler_type=Refinement,
    study="P71",
    workers_count=12,
    timeout=1200,
    max_starts=19950,
    extra_files=(),
):
    verify(1 <= workers_count <= 64, "Workers must be between 1 and 64")
    out.mkdir()
    start = time.monotonic()
    try:
        root, sim, compiled = verified_inputs(deps)
        source = read(HERE / "results/p67.json")
        verify(source["engine"] == compiled and len(source["teams"]) == 210, "P67 drift")
        hashes = {f: digest(HERE / f) for f in (*FILES, *extra_files)}
        manifest = dict(
            revision=revision(HERE),
            files=hashes,
            compiled=compiled,
            items=ITEMS,
            study=study,
            workers=workers_count,
            timeout=timeout,
            max_starts=max_starts,
        )
        timings = {}
        atomic(out / "manifest.json", manifest)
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
            sampler = sampler_type(root, verifier, source["species_pool"])
            rows: list[dict] = [
                dict(i=i, builds=[sampler.preset(t["team"])], counts={})
                for i, t in enumerate(source["teams"])
            ]
            workers = [node("emerald_worker.js") for _ in range(workers_count)]
            executor = stack.enter_context(ThreadPoolExecutor(workers_count))
            guard = Guard([verifier, *workers], out, max(1, timeout - (time.monotonic() - start)))
            stack.callback(guard.close)

            def panel(label, n):
                schedules = [schedule(tower, f"{study}-{label}-{i}", 70, True) for i in range(n)]
                atomic(out / f"{label}-panel.json", schedules)
                for proc in workers:
                    verify(ask(proc, dict(schedules=schedules)) == n, "Panel size")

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
                        teams = [row["builds"][j]["team"] for j in ids]
                        results = ask(proc, dict(evaluateTeams=teams, buildAware=True))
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
                            key: sum(r[key] for r in results) for key in ("games", "caps")
                        }
                        row["counts"][stage]["starts"] = len(teams) * n
                        atomic(out / f"row-{i}.json", row)

                list(executor.map(batch, range(workers_count)))
                timings[stage] = time.monotonic() - phase_start
                atomic(out / "timings.json", timings)
                guard.check()
                atomic(out / f"{stage}.json", rows)

            panel("screen", 2)
            for g in range(4):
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
            for key in ("games", "caps", "starts")
        }
        verify(totals["starts"] <= max_starts and totals["games"] <= 70 * max_starts, "Budget")
        record = dict(
            **manifest,
            **totals,
            rows=rows,
            timings=timings,
            rejected=dict(sampler.rejected),
            seconds=time.monotonic() - start,
        )
        atomic(out / "raw.json", record)
        atomic(out / "status.json", dict(phase="complete", seconds=record["seconds"], **totals))
    except BaseException as error:
        atomic(out / "status.json", dict(phase="failed", reason=str(error)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

"""Replay P54 finalists and test lower-tail selection on new opponent banks."""

import argparse
import gzip
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import cache
from pathlib import Path

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p41 import Guard
from pokemon.p46 import trio
from pokemon.p49 import POINTS, lineup
from pokemon.p53 import generate, methods, play, stream
from pokemon.p53_report import read
from pokemon.p55_analysis import picks, summarize
from pokemon.scale_audit import verify


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(proc, i, phase, n, study=55):
    bank = generate(proc, i, phase, study)
    rng = stream("panel", i, phase, study=study)
    ordered = []
    while len(ordered) < n:
        rival = trio(rng, bank)
        if rival not in ordered:
            ordered.append(rival)
    return [lineup(bank, t) for t in ordered]


def games(proc, teams, rivals, pairs, label, policy="GG"):
    repeated = [r for r in rivals for _ in range(pairs)]
    outcomes = play(
        proc, teams, repeated, [f"{label}-{j}" for j in range(len(repeated))], policy=policy
    )
    grouped = ["".join(outcomes[j : j + pairs]) for j in range(0, len(outcomes), pairs)]
    n = len(rivals)
    return [grouped[j : j + n] for j in range(0, len(grouped), n)]


@cache
def archived_panels():
    return json.loads(gzip.decompress((HERE / "results/p54-practice.json.gz").read_bytes()))


def selection(proc, row):
    i = row["i"]
    panels = archived_panels()[i]
    original, rematch = [], []
    for j, key in enumerate(methods(54)):
        rivals = panels[int(key.endswith("_rotate"))]
        teams = [row["teams"][j]]
        old = games(proc, teams, rivals, 1, f"P54-train-{i}-7")[0]
        verify(
            sum(POINTS[x] for p in old for x in p) / 24 == row["diagnostics"][j]["training"][-1],
            "Historical score failed replay",
        )
        original.append(old)
        rematch.append(games(proc, teams, rivals, 4, f"P55-rematch-{i}")[0])
    select = games(proc, row["teams"], panel(proc, i, 1, 24), 2, f"P55-select-{i}")
    return dict(i=i, original=original, rematch=rematch, select=select, picks=picks(select))


def execute(deps, out, worker, phases, files, frozen=True):
    out.mkdir()
    start = time.monotonic()
    _, sim, compiled = verified_inputs(deps)
    source = HERE / "results/p54.json"
    base = read(source) if frozen else dict(compiled=compiled, rows=[dict(i=i) for i in range(64)])
    verify(compiled == base["compiled"], "Simulator drift")
    hashes = {name: digest(HERE / name) for name in files}
    manifest = dict(
        revision=revision(HERE),
        compiled=compiled,
        files=hashes,
        input=digest(source) if frozen else None,
    )
    atomic(out / "manifest.json", manifest)
    try:
        with ExitStack() as stack:
            workers = [
                stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / worker), str(sim)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                for _ in range(14)
            ]
            executor = stack.enter_context(ThreadPoolExecutor(14))
            guard = Guard(workers, out, 1800)
            stack.callback(guard.close)
            for name, fn in phases:
                atomic(out / "status.json", dict(phase=name))

                def batch(k, fn=fn, name=name):
                    try:
                        for i in range(k, 64, 14):
                            guard.check()
                            row = base["rows"][i]
                            verify(row["i"] == i, "Input order")
                            atomic(out / f"{name}-{i}.json", fn(workers[k], row))
                    except Exception:
                        guard.reason = "Worker failed"
                        raise

                list(executor.map(batch, range(14)))
                guard.check()
        verify(
            (not frozen or digest(source) == manifest["input"])
            and all(digest(HERE / k) == v for k, v in hashes.items()),
            "Inputs changed",
        )
        rows = [read(out / f"{phases[-1][0]}-{i}.json") for i in range(64)]
        return dict(**manifest, rows=rows)
    except BaseException as e:
        atomic(out / "status.json", dict(phase="failed", reason=str(e)))
        raise
    finally:
        atomic(out / "time.json", dict(seconds=time.monotonic() - start))


def run(deps, out):
    def test(proc, row):
        i = row["i"]
        saved = read(out / f"select-{i}.json")
        verify(saved["i"] == i and saved["picks"] == picks(saved["select"]), "Freeze drift")
        result = games(proc, row["teams"], panel(proc, i, 2, 32), 4, f"P55-test-{i}")
        return dict(**saved, test=result)

    result = execute(
        deps,
        out,
        "p49.js",
        [("select", selection), ("test", test)],
        [
            "p55.py",
            "results/p54-practice.json.gz",
            "p55_analysis.py",
            "p53.py",
            "p49.js",
            "p46.js",
            "generation_policy.js",
        ],
    )
    result["summary"] = summarize(result["rows"])
    atomic(out / "p55.json", result)
    atomic(out / "status.json", dict(phase="complete"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

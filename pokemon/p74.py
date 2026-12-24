"""Pair roster, build and bounded player evolution across fresh Tower lists."""

import argparse
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from queue import Queue

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p41 import Guard
from pokemon.p42 import mutate
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p69_analysis import identity
from pokemon.p71 import FILES
from pokemon.p74_builds import NoCrossError, OpenRefinement
from pokemon.scale_audit import verify

ARMS = ("build", "roster", "joint")
SEEDS = 32
SOURCES = (*FILES, "p42.py", "p74_builds.py", "p74.py", "program_player.js")


def best(ids, scores):
    return min(ids, key=lambda i: (-sum(scores[str(i)]), i))


def breed_rules(left, right, rng):
    a, b = left or [], right or []
    merged = a[: rng.randrange(len(a) + 1)] + b[rng.randrange(len(b) + 1) :]
    return mutate(merged[:3], rng) or None


def advance(row, sampler):
    last = row["rounds"][-1]
    seed, arm = row["seed"], row["arm"]
    builds = row["candidates"]
    seen = {identity(b["team"]) for b in builds}
    rng = random.Random(f"P74-{seed}-{arm}-{len(row['rounds'])}")
    rules = random.Random(f"P74-rules-{seed}-{len(row['rounds'])}")
    ids = [last["winner"]]
    for _ in range(7):
        for _retry in range(32):
            draws = [rng.sample(last["ids"], 3)]
            a = best(draws[0], last["scores"])
            draws.append(rng.sample([j for j in last["ids"] if j != a], 3))
            b = best(draws[1], last["scores"])
            x, y = builds[a], builds[b]
            try:
                child = sampler.child(rng, x, y, seen, open_species=arm != "build")
                break
            except NoCrossError:
                sampler.rejected["pair"] += 1
        else:
            raise NoCrossError("No feasible parent pair")
        child.update(
            parents=[a, b],
            draws=draws,
            retries=_retry,
            program=breed_rules(x["program"], y["program"], rules) if arm == "joint" else None,
        )
        ids.append(len(builds))
        builds.append(child)
    return ids


def evaluate(proc, panels, entries):
    unique = {}
    keys = []
    for b in entries:
        key = dump([b["team"], b["program"]])
        keys.append(key)
        unique[key] = b
    verify(ask(proc, dict(schedules=panels)) == len(panels), "Schedule count")
    batch = ask(
        proc,
        dict(
            evaluateTeams=[b["team"] for b in unique.values()],
            programs=[b["program"] for b in unique.values()],
            buildAware=True,
        ),
    )
    scores = {}
    for k, r in zip(unique, batch, strict=True):
        v = r["lengths"]
        verify(
            len(v) == len(panels)
            and all(type(x) is int and 0 <= x <= 70 for x in v)
            and sum(min(x + 1, 70) for x in v) == r["games"],
            "Score accounting",
        )
        scores[k] = v
    return [scores[k] for k in keys], dict(
        games=sum(r["games"] for r in batch),
        caps=sum(r["caps"] for r in batch),
        starts=len(unique) * len(panels),
        requested=len(entries) * len(panels),
    )


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    try:
        root, sim, engine = verified_inputs(deps)
        source = read(HERE / "results/p67.json")
        verify(engine == source["engine"] and len(source["teams"]) == 210, "Input drift")
        manifest: dict = dict(
            revision=revision(HERE),
            compiled=engine,
            files={f: digest(HERE / f) for f in SOURCES},
            workers=14,
        )
        atomic(out / "manifest.json", manifest)
        tower = Streak(root)
        with ExitStack() as stack:

            def node(script):
                return stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / script), str(sim), str(root)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )

            validator = node("p18_validate.js")
            workers = [node("emerald_worker.js") for _ in range(14)]
            pool = stack.enter_context(ThreadPoolExecutor(14))
            guard = Guard([validator, *workers], out, 1200 - (time.monotonic() - start))
            stack.callback(guard.close)
            sampler = OpenRefinement(root, validator, source["species_pool"])
            originals = [sampler.preset(t["team"]) for t in source["teams"]]
            sampler.presets = {}
            for b in originals:
                for m in b["team"]:
                    sampler.presets.setdefault(m["species"], m)
            rows: list[list[dict]] = []
            for seed, i in enumerate(random.Random("P74-lineups").sample(range(210), SEEDS)):
                founders = [originals[i]]
                rng = random.Random(f"P74-founders-{seed}")
                seen = {identity(founders[0]["team"])}
                founders.extend(sampler.fresh(rng, founders, [0], seen) for _ in range(7))
                for b in founders:
                    b["program"] = None
                rows.append(
                    [
                        dict(seed=seed, original=i, arm=a, candidates=deepcopy(founders), rounds=[])
                        for a in ARMS
                    ]
                )
            available = Queue()
            for w in workers:
                available.put(w)
            counts = {}

            def phase(label, n, groups):
                atomic(
                    out / "status.json",
                    dict(stage=label, seconds=time.monotonic() - start, counts=counts),
                )

                def work(seed):
                    guard.check()
                    panels = [
                        schedule(tower, f"P74-{seed}-{label}-{j}", 70, True) for j in range(n)
                    ]
                    atomic(out / f"{label}-{seed}.json", panels)
                    worker = available.get()
                    try:
                        return evaluate(worker, panels, groups[seed])
                    finally:
                        available.put(worker)

                results = list(pool.map(work, range(SEEDS)))
                guard.check()
                counts[label] = {
                    k: sum(c[k] for _, c in results)
                    for k in ("starts", "requested", "games", "caps")
                }
                return [scores for scores, _ in results]

            for g in range(6):
                entrants = []
                batches = []
                for group in rows:
                    ids = []
                    for r in group:
                        if g == 5:
                            ids.append(sorted({0, *(v["winner"] for v in r["rounds"])}))
                        else:
                            ids.append(advance(r, sampler) if g else list(range(8)))
                    entrants.append(ids)
                    batches.append(
                        [r["candidates"][i] for r, idx in zip(group, ids, strict=True) for i in idx]
                    )
                stage = f"round-{g}" if g < 5 else "select"
                values = phase(stage, 3 if g < 5 else 4, batches)
                for group, indices, v in zip(rows, entrants, values, strict=True):
                    it = iter(v)
                    for r, ids in zip(group, indices, strict=True):
                        scores = {str(i): next(it) for i in ids}
                        panel = dict(ids=ids, scores=scores, winner=best(ids, scores))
                        if g == 5:
                            r["selection"] = panel
                        else:
                            r["rounds"].append(panel)
                    verify(next(it, None) is None, "Unused scores")
                atomic(out / f"{stage}.json", rows)
            batches = []
            for group in rows:
                fixed, roster, joint = [r["candidates"][r["selection"]["winner"]] for r in group]
                batches.append(
                    [
                        group[0]["candidates"][0],
                        fixed,
                        roster,
                        joint,
                        dict(joint, program=None),
                        dict(roster, program=joint["program"]),
                    ]
                )
            labels = ["original", *ARMS, "joint_fixed", "roster_joint"]
            tests = [dict(zip(labels, v, strict=True)) for v in phase("test", 12, batches)]
        totals = {k: sum(v[k] for v in counts.values()) for k in counts["test"]}
        verify(totals["requested"] <= 16128 and totals["games"] <= 1128960, "Budget")
        verify(all(digest(HERE / f) == h for f, h in manifest["files"].items()), "Code drift")
        record = dict(
            **manifest,
            rows=rows,
            tests=tests,
            counts=counts,
            totals=totals,
            seconds=time.monotonic() - start,
            rejected=dict(sampler.rejected),
        )
        atomic(out / "raw.json", record)
        atomic(out / "status.json", dict(stage="complete", **totals, seconds=record["seconds"]))
    except BaseException as error:
        atomic(out / "status.json", dict(stage="failed", reason=str(error)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.deps, args.out)

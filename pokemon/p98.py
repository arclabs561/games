"""Compare richer build edits, standard crossover and independent draws on matched Tower lists."""

import argparse
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from queue import Queue

from pokemon import p98_ops
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p69_analysis import identity, verify_team
from pokemon.p71_builds import friendship
from pokemon.p74 import SOURCES, evaluate
from pokemon.p74_builds import NoCrossError, OpenRefinement
from pokemon.p75 import ITEMS
from pokemon.p76_pool import prepare
from pokemon.scale_audit import verify

ARMS = ("random", "standard", "mixed")
RUNS, WIDTH, ROUNDS, ATTEMPTS = 24, 16, 4, 16
BUDGET = RUNS * (len(ARMS) * ROUNDS * (2 * WIDTH + 6) + (WIDTH + len(ARMS)) * ATTEMPTS)


def restrict_routes(pool):
    """Exclude egg inheritance and unknown machine/tutor sources before any draws."""
    for name, options in pool.options.items():
        for move, routes in list(options.items()):
            verified = [
                r
                for r in routes
                if r is None
                or r["kind"] == "level"
                or (
                    r["kind"] in ("machines", "tutors")
                    and r["resource"] is not None
                    and r["resource"].get("availability", "").startswith("verified")
                )
            ]
            if verified:
                options[move] = verified
            else:
                del options[move]
        pool.moves[name] = sorted(options)
        verify(bool(options), f"Empty move catalog for {name}")
    pool._cached_valid.cache_clear()


def draw(sampler, rng, seen):
    """Draw the species before the set. Give a difficult full draw several tries."""
    names = sorted(sampler.presets)
    for _ in range(200):
        trio = rng.sample(names, 3)
        preset = rng.randrange(2) == 0
        for _ in range(1 if preset else 16):
            if preset:
                team = [
                    dict(deepcopy(sampler.presets[n]), item=item)
                    for n, item in zip(trio, rng.sample(ITEMS, 3), strict=True)
                ]
                states = [None] * 3
            else:
                members = [sampler.member(rng, n) for n in trio]
                team = [dict(m, happiness=friendship(m["moves"])) for m, _ in members]
                states = [s for _, s in members]
            key = identity(team)
            if key in seen:
                sampler.rejected["duplicate"] += 1
                continue
            if sampler.accepted(team):
                seen.add(key)
                return dict(
                    team=team,
                    stats=sampler.stats(team),
                    states=states,
                    program=None,
                    origin="preset" if preset else "draw",
                    parents=[],
                    op="draw",
                    slot=None,
                )
    raise ValueError("Exhausted independent proposals")


def choose(ids, scores, rng):
    """Uniform tie break, independent of age and the candidate's array index."""
    best = max(sum(scores[str(i)]) for i in ids)
    return rng.choice([i for i in ids if sum(scores[str(i)]) == best])


def breed(sampler, arm, tag, last, builds, seen):
    edits = random.Random(tag + "-edits")
    if arm == "random":
        return draw(sampler, edits, seen)
    parents = random.Random(tag + "-parents")
    for retries in range(32):
        available = last["ids"].copy()
        draws, sources = [], []
        for _ in range(2):
            draws.append(parents.sample(available, 3))
            sources.append(choose(draws[-1], last["scores"], parents))
            available.remove(sources[-1])
        a, b = (builds[i] for i in sources)
        try:
            if arm == "standard":
                child = sampler.child(edits, a, b, seen, open_species=True)
            elif arm == "mixed":
                child = p98_ops.child(sampler, edits, a, b, seen)
            else:
                raise ValueError(arm)
        except NoCrossError:
            sampler.rejected["pair"] += 1
            continue
        return dict(
            child, parents=sources, draws=draws, retries=retries, program=None, origin="evolved"
        )
    raise NoCrossError("No admissible parent pair")


def entrants(sampler, row, g):
    builds = row["candidates"]
    if not g:
        return list(range(WIDTH))
    if g == ROUNDS:
        # Repeated winners still occupy one of the four reserved selection slots.
        return [p["winner"] for p in row["rounds"]]
    last = row["rounds"][-1]
    ids = [last["winner"]]
    seen = {identity(b["team"]) for b in builds}
    for slot in range(1, WIDTH):
        child = breed(sampler, row["arm"], f"P98-{row['run']}-{g}-{slot}", last, builds, seen)
        verify_team(child["team"], child["stats"])
        ids.append(len(builds))
        builds.append(child)
    return ids


def record(row, ids, values, label):
    scores = {}
    for i in ids:
        v = next(values)
        verify(scores.setdefault(str(i), v) == v, "Repeated winner changed score")
    winner = choose(
        list(dict.fromkeys(ids)), scores, random.Random(f"P98-{row['run']}-{label}-tie")
    )
    result = dict(ids=ids, scores=scores, winner=winner)
    if label == "select":
        row["selection"] = result
    else:
        row["rounds"].append(result)


def finalists(group):
    return group[0]["candidates"][:WIDTH] + [
        r["candidates"][r["selection"]["winner"]] for r in group
    ]


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    atomic(out / "status.json", dict(stage="setup"))
    try:
        root, sim, compiled = verified_inputs(deps)
        sources = (
            *SOURCES,
            "p98.py",
            "p98_ops.py",
            "p75.py",
            "p76_pool.py",
            "results/width.json",
            "overnight.py",
            "emerald_eligibility.py",
            "emerald_probe.py",
            "p69_analysis.py",
            "p76_analysis.py",
            "move_metadata.py",
            "tower_catalog.py",
            "p12_panel.py",
            "emerald_pool.py",
        )
        manifest: dict = dict(
            revision=revision(HERE),
            compiled=compiled,
            workers=14,
            files={f: digest(HERE / f) for f in sources},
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
            workers = [node("emerald_worker.js") for _ in range(manifest["workers"])]
            pool = stack.enter_context(ThreadPoolExecutor(len(workers)))
            guard = Guard([validator, *workers], out, 1200 - (time.monotonic() - start))
            stack.callback(guard.close)
            sampler = OpenRefinement(root, validator, Box(root).names)
            sampler.presets = prepare(sampler, root)
            restrict_routes(sampler.pool)
            p98_ops.configure(sampler, root)
            groups: list[list[dict]] = []
            for run_id in range(1, RUNS + 1):
                seen = set()
                base = [
                    draw(sampler, random.Random(f"P98-{run_id}-start-{j}"), seen)
                    for j in range(WIDTH)
                ]
                groups.append(
                    [dict(run=run_id, arm=a, candidates=deepcopy(base), rounds=[]) for a in ARMS]
                )
            available = Queue()
            for w in workers:
                available.put(w)
            counts = {}

            def phase(label, n, batches):
                guard.check()
                atomic(
                    out / "status.json",
                    dict(stage=label, seconds=time.monotonic() - start, counts=counts),
                )

                def play(index):
                    prefix = "P98-test" if label == "test" else f"P98-{index + 1}-{label}"
                    panels = [schedule(tower, f"{prefix}-{j}", 70, True) for j in range(n)]
                    if label != "test" or index == 0:
                        atomic(out / f"{prefix}.json", panels)
                    worker = available.get()
                    try:
                        return evaluate(worker, panels, batches[index])
                    finally:
                        available.put(worker)

                results = list(pool.map(play, range(RUNS)))
                guard.check()
                counts[label] = {
                    k: sum(c[k] for _, c in results)
                    for k in ("starts", "requested", "games", "caps")
                }
                return [v for v, _ in results]

            for g in range(ROUNDS + 1):
                label = f"round-{g}" if g < ROUNDS else "select"
                entries = [[entrants(sampler, r, g) for r in group] for group in groups]
                batches = [
                    [r["candidates"][i] for r, ids in zip(group, sets, strict=True) for i in ids]
                    for group, sets in zip(groups, entries, strict=True)
                ]
                scores = phase(label, 6 if g == ROUNDS else 2, batches)
                for group, sets, vs in zip(groups, entries, scores, strict=True):
                    values = iter(vs)
                    for r, ids in zip(group, sets, strict=True):
                        record(r, ids, values, label)
                    verify(next(values, None) is None, "Scores left over")
                atomic(out / ("frozen.json" if g == ROUNDS else label + ".json"), groups)
            tests = phase("test", ATTEMPTS, [finalists(group) for group in groups])
        verify(sum(c["requested"] for c in counts.values()) == BUDGET, "Attempt budget")
        verify(sum(c["games"] for c in counts.values()) <= 70 * BUDGET, "Battle budget")
        verify(all(digest(HERE / k) == v for k, v in manifest["files"].items()), "Source changed")
        atomic(
            out / "raw.json",
            dict(
                **manifest,
                counts=counts,
                tests=tests,
                frozen=digest(out / "frozen.json"),
                panel=digest(out / "P98-test.json"),
                rejected=dict(sampler.rejected),
                seconds=time.monotonic() - start,
            ),
        )
        atomic(
            out / "status.json",
            dict(stage="complete", counts=counts, seconds=time.monotonic() - start),
        )
    except BaseException as error:
        atomic(out / "status.json", dict(stage="failed", reason=str(error)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.deps, args.out)

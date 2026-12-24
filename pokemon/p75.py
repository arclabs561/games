"""Screen distinct Emerald trios and measure paired one-edit sensitivity."""

import argparse
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from queue import Queue

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p69_analysis import identity, lengths
from pokemon.p71_builds import Refinement
from pokemon.p74 import SOURCES
from pokemon.scale_audit import verify

ITEMS = ("Lum Berry", "Leftovers", "Sitrus Berry")
OPS = ("move", "item", "training", "specimen")


def variants(sampler, team, states, draw):
    rng = random.Random(f"P75-edits-{draw}")
    base = dict(team=team, states=states, op="original", slot=None, stats=sampler.stats(team))
    builds = [base]
    seen = {identity(team)}
    for op in OPS:
        for _ in range(3):
            for _attempt in range(10000):
                b = sampler.proposal(rng, [base], [0])
                if b is None or b["op"] != op:
                    continue
                key = identity(b["team"])
                if key in seen or not sampler.accepted(b["team"]):
                    continue
                seen.add(key)
                builds.append(dict(b, stats=sampler.stats(b["team"])))
                break
            else:
                raise ValueError(f"No {op} edit for {draw}")
    return builds


def prior_teams(archive, used):
    candidates = []
    for group, t in zip(archive["rows"], archive["tests"], strict=True):
        for r, k in zip(group, ("build", "roster", "joint_fixed"), strict=True):
            b = r["candidates"][r["selection"]["winner"]]
            candidates.append((sum(t[k]), b, dict(seed=r["seed"], arm=r["arm"])))
    kept = []
    for _, b, ref in sorted(candidates, key=lambda x: -x[0]):
        key = tuple(sorted(m["species"] for m in b["team"]))
        if key not in used:
            used.add(key)
            kept.append((b, ref))
            if len(kept) == 3:
                return kept
    raise ValueError("Missing reference teams")


def sample(sampler, source):
    presets: dict[str, dict] = {}
    for t in source["teams"]:
        for m in sampler.preset(t["team"])["team"]:
            presets.setdefault(m["species"], m)
    verify(len(presets) == 108, "Preset pool drift")
    rng = random.Random("P75-trios")
    triples = list(combinations(sorted(presets), 3))
    rng.shuffle(triples)
    teams = []
    for triple in triples:
        names = list(triple)
        rng.shuffle(names)
        team = [dict(presets[n], item=item) for n, item in zip(names, ITEMS, strict=True)]
        if sampler.accepted(team):
            teams.append(team)
            if len(teams) == 20000:
                return presets, teams
    raise ValueError("Not enough valid triples")


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    try:
        root, sim, engine = verified_inputs(deps)
        source = read(HERE / "results/p67.json")
        verify(source["engine"] == engine, "Engine drift")
        files = {f: digest(HERE / f) for f in (*SOURCES, "results/p74.json", "p75.py")}
        manifest = dict(revision=revision(HERE), compiled=engine, files=files, workers=14)
        atomic(out / "manifest.json", manifest)
        tower = Streak(root)
        counts = {}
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
            executor = stack.enter_context(ThreadPoolExecutor(14))
            guard = Guard([validator, *workers], out, 2400 - (time.monotonic() - start))
            stack.callback(guard.close)
            sampler = Refinement(root, validator, source["species_pool"])
            presets, teams = sample(sampler, source)
            screen: list[dict] = [dict(names=[m["species"] for m in t]) for t in teams]
            initial_rejections = dict(sampler.rejected)
            atomic(out / "draws.json", screen)
            available = Queue()
            for proc in workers:
                available.put(proc)

            def phase(label, indices, entries):
                panels = [schedule(tower, f"P75-{label}-{i}", 70, True) for i in indices]
                n = len(panels)
                name = f"screen-{indices[0]}" if label == "screen" else label
                atomic(out / f"{name}-panels.json", panels)
                for w in workers:
                    verify(ask(w, dict(schedules=panels)) == n, "Panel size")
                size = max(1, 16 // n)

                def batch(k):
                    guard.check()
                    proc = available.get()
                    try:
                        part = entries[k : k + size]
                        result = ask(proc, dict(evaluateTeams=part, buildAware=True))
                        verify(len(result) == len(part), "Batch size")
                        return result
                    finally:
                        available.put(proc)

                data = []
                for chunk in executor.map(batch, range(0, len(entries), size)):
                    data.extend(chunk)
                    if len(data) % 256 == 0 or len(data) == len(entries):
                        atomic(
                            out / "status.json",
                            dict(
                                stage=name,
                                done=len(data),
                                total=len(entries),
                                elapsed=time.monotonic() - start,
                                counts=counts,
                            ),
                        )
                for r in data:
                    lengths(r["lengths"], n)
                    verify(sum(min(x + 1, 70) for x in r["lengths"]) == r["games"], "First failure")
                counts[name] = dict(
                    games=sum(r["games"] for r in data),
                    starts=len(data) * n,
                    caps=sum(r["caps"] for r in data),
                )
                atomic(out / f"{name}.json", data)
                return [r["lengths"] for r in data]

            promoted = []
            for g in range(5):
                first = 4000 * g
                scores = phase("screen", [g], teams[first : first + 4000])
                for j, v in enumerate(scores):
                    screen[first + j]["score"] = v[0]
                promoted.extend(
                    sorted(range(first, first + 4000), key=lambda i: -screen[i]["score"])[:120]
                )
            retest = phase("retest", range(5), [teams[i] for i in promoted])
            for i, v in zip(promoted, retest, strict=True):
                screen[i]["retest"] = v
            top = sorted(promoted, key=lambda i: (-sum(screen[i]["retest"]), i))[:24]
            finalists: list[dict] = [
                dict(draw=i, prior=None, builds=variants(sampler, teams[i], [None] * 3, i))
                for i in top
            ]
            used = {tuple(sorted(screen[i]["names"])) for i in top}
            for k, (b, ref) in enumerate(prior_teams(read(HERE / "results/p74.json"), used), 1):
                verify(sampler.accepted(b["team"]), "Prior legality")
                finalists.append(
                    dict(draw=-k, prior=ref, builds=variants(sampler, b["team"], b["states"], -k))
                )
            builds = [b for f in finalists for b in f["builds"]]
            for label, n in (("select", 8), ("test", 24)):
                scores = phase(label, range(n), [b["team"] for b in builds])
                for b, v in zip(builds, scores, strict=True):
                    b[label] = v
                if label == "select":
                    for f in finalists:
                        f["winner"] = max(range(13), key=lambda j: sum(f["builds"][j]["select"]))
                    atomic(out / "frozen.json", finalists)
        verify(all(digest(HERE / f) == v for f, v in files.items()), "Code drift")
        totals = {k: sum(v[k] for v in counts.values()) for k in ("starts", "games", "caps")}
        verify(totals["starts"] == 34232 and totals["games"] <= 2396240, "Budget")
        seconds = time.monotonic() - start
        atomic(
            out / "raw.json",
            dict(
                **manifest,
                screen=screen,
                presets=presets,
                items=ITEMS,
                finalists=finalists,
                counts=counts,
                totals=totals,
                seconds=seconds,
                initial_rejections=initial_rejections,
                rejected=dict(sampler.rejected),
            ),
        )
        atomic(out / "status.json", dict(stage="complete", seconds=seconds, **totals))
    except BaseException as error:
        atomic(out / "status.json", dict(stage="failed", reason=str(error)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)

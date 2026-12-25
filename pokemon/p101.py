"""P101. Run three matched team searches, then freeze and test using full Tower streaks."""

import argparse
import hashlib
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from queue import Queue

from pokemon import p98_ops, p101_ops
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.evolution_trace import battle_key, lineup
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, atomic, dump, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p69_analysis import identity, verify_team
from pokemon.p74 import SOURCES
from pokemon.p74_builds import OpenRefinement
from pokemon.p76_pool import prepare
from pokemon.p98 import WIDTH, breed, draw, restrict_routes
from pokemon.p100 import FILES
from pokemon.p101_play import Judge
from pokemon.p101_selection import nominees, race, rank
from pokemon.scale_audit import verify

ARMS = ("random", "standard", "refined")
RUNS, ROUNDS, ATTEMPTS = 8, 4, 2
LIMIT = 7200
PLAYERS = {"p70": "local:p70", "search": "search"}
SCRIPTS = (
    *SOURCES,
    *FILES,
    "p101.py",
    "p101_ops.py",
    "p101_selection.py",
    "p101_play.py",
    "frontier_setup.py",
    "sources.py",
    "emerald_builds.py",
    "scale_audit.py",
    "dome.py",
    "tower.py",
    "results/duel.json",
    "p98.py",
    "p98_ops.py",
    "p75.py",
    "p76_pool.py",
    "p76_analysis.py",
    "p98_report.py",
    "evolution_trace.py",
    "ev_neighbors.py",
    "move_metadata.py",
    "tower_catalog.py",
    "emerald_pool.py",
    "p12_panel.py",
    "overnight.py",
    "results/width.json",
    "tournament_run.py",
    "emerald_eligibility.py",
    "p69_analysis.py",
    "p41.py",
)


def fingerprint(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def streak(records):
    for i, r in enumerate(records):
        if r["winner"] != "p1" or r["capped"]:
            verify(i == len(records) - 1, "Played after a failure")
            return i
    verify(len(records) == 70, "Incomplete winning streak")
    return 70


def panel(tower, label, n):
    return [schedule(tower, f"P101-{label}-{j}", 70, True) for j in range(n)]


def selection_spots(tower, run):
    places = []
    for i, p in enumerate(panel(tower, f"{run}-look", 2)):
        position = 15 + 7 * i + random.Random(f"P101-{run}-position-{i}").randrange(7)
        places.append(dict(position=position, spot=p[position - 1]))
    return places


def founders(sampler, run):
    seen, battles, orders = set(), set(), set()
    builds = []
    for attempt in range(1000):
        b = draw(sampler, random.Random(f"P101-{run}-start-{attempt}"), seen)
        if battle_key(b) in battles or lineup(b) in orders:
            continue
        builds.append(b)
        battles.add(battle_key(b))
        orders.add(lineup(b))
        if len(builds) == WIDTH:
            return builds
    raise ValueError("Founder limit")


def population(sampler, row, g):
    if not g:
        return list(range(WIDTH))
    if row["arm"] == "refined":
        return p101_ops.advance(sampler, row, g)
    builds = row["candidates"]
    seen = {identity(b["team"]) for b in builds}
    last = row["rounds"][-1]
    ids = [last["winner"]]
    for j in range(1, WIDTH):
        b = breed(sampler, row["arm"], f"P101-{row['run']}-{g}-{j}", last, builds, seen)
        verify_team(b["team"], b["stats"])
        ids.append(len(builds))
        builds.append(b)
    return ids


class Matches:
    """Cache only identical full simulator inputs and verify checkpoints on reuse."""

    def __init__(self, out, guard, workers, executor, code):
        self.out, self.guard, self.executor = out, guard, executor
        self.code = code
        self.available = Queue()
        for worker in workers:
            self.available.put(worker)
        self.requested = 0
        self.jobs = set()

    def play(self, job):
        key, team, opponents, player = job
        self.guard.check()
        path = self.out / f"{key}.json"
        if path.exists():
            saved = json.loads(path.read_bytes())
            verify(
                saved["job"] == key and saved["sha256"] == fingerprint(saved["records"]),
                "Invalid cached battle",
            )
            return saved["records"]
        worker = self.available.get()
        try:
            result = worker.streak(team, opponents, PLAYERS[player])
            if len(opponents) == 1:
                verify(len(result) == 1, "Single battle missing")
            else:
                streak(result)
            atomic(path, dict(job=key, records=result, sha256=fingerprint(result)))
            return result
        finally:
            self.available.put(worker)

    def batch(self, work):
        unique = {}
        keys = []
        for team, opponents, player in work:
            key = fingerprint([self.code, team, opponents, player])
            keys.append(key)
            unique[key] = (key, team, opponents, player)
        self.requested += len(keys)
        self.jobs.update(keys)
        results = dict(zip(unique, self.executor.map(self.play, unique.values()), strict=True))
        self.guard.check()
        return [results[k] for k in keys]


def practice(matches, groups, panels, entries):
    work = []
    for row, ids in zip(groups, entries, strict=True):
        for i in ids:
            for p in panels[row["run"]]:
                work.append((row["candidates"][i]["team"], p, "p70"))
    values = iter(map(streak, matches.batch(work)))
    result = [
        {str(i): [next(values) for _ in panels[r["run"]]] for i in ids}
        for r, ids in zip(groups, entries, strict=True)
    ]
    verify(next(values, None) is None, "Unused practice outcome")
    return result


def update(matches, rows, schedules, entries, g):
    scores = practice(matches, rows, {k: v[:2] for k, v in schedules.items()}, entries)
    # Batch the successive retests across runs while keeping the selection rule pure.
    tags = [f"P101-{r['run']}-round-{g}" for r in rows]
    top = [
        rank(ids, s, tag + "-initial")[:4]
        for ids, s, tag in zip(entries, scores, tags, strict=True)
    ]
    first = practice(matches, rows, {k: v[2:3] for k, v in schedules.items()}, top)
    second = []
    for row, s, t, ids, tag in zip(rows, scores, first, top, tags, strict=True):
        merged = {k: s[k] + v for k, v in t.items()}
        second.append(rank(ids, merged, tag + "-retest-0")[:2] if row["arm"] == "refined" else ids)
    more = practice(matches, rows, {k: v[3:4] for k, v in schedules.items()}, second)
    adaptive = [i for i, r in enumerate(rows) if r["arm"] == "refined"]
    final = practice(
        matches,
        [rows[i] for i in adaptive],
        {k: v[4:] for k, v in schedules.items()},
        [second[i] for i in adaptive],
    )
    last = dict(zip(adaptive, final, strict=True))
    for j, row in enumerate(rows):

        def values(ids, offset, count, j=j):
            stages = [first[j], more[j], last.get(j, {})][offset : offset + count]
            return {str(i): [stage[str(i)][0] for stage in stages] for i in ids}

        row["rounds"].append(race(entries[j], scores[j], tags[j], j in last, values))


def select(matches, rows, tower):
    panels = {i: panel(tower, f"{i}-nominate", 6) for i in range(1, RUNS + 1)}
    pairs = {i: selection_spots(tower, i) for i in panels}
    ids = [nominees(r["rounds"]) for r in rows]
    scores = practice(matches, rows, panels, ids)
    work = []
    for r, group, values in zip(rows, ids, scores, strict=True):
        top = rank(group, values, f"P101-{r['run']}-nominate-tie")[:2]
        r["selection"] = dict(ids=group, scores=values, top=top)
        for i in top:
            for p in pairs[r["run"]]:
                work.append((r["candidates"][i]["team"], [p["spot"]], "search"))
    atomic(matches.out.parent / "shortlist.json", rows)
    played = iter(matches.batch(work))
    for r in rows:
        s = r["selection"]
        s["battles"] = [[next(played)[0] for _ in range(2)] for _ in range(2)]
        wins = [
            sum(b["winner"] == "p1" and not b["capped"] for b in group) for group in s["battles"]
        ]
        s.update(chosen=int(wins[1] > wins[0]), positions=[p["position"] for p in pairs[r["run"]]])
        s["winner"] = s["top"][s["chosen"]]
    return dict(nominate=panels, spots=pairs)


def confirm(matches, rows, tower):
    # This is called only after the frozen record has been written.
    panels = {i: panel(tower, f"{i}-test", ATTEMPTS) for i in range(1, RUNS + 1)}
    work = [
        (r["candidates"][r["selection"]["winner"]]["team"], p, player)
        for r in rows
        for p in panels[r["run"]]
        for player in PLAYERS
    ]
    results = iter(matches.batch(work))
    scores = [{p: [] for p in PLAYERS} for _ in rows]
    for s in scores:
        for _ in range(ATTEMPTS):
            for player in PLAYERS:
                s[player].append(next(results))
    return panels, scores


def run(deps, out, workers):
    verify(1 <= workers <= 14, "Worker budget")
    start = time.monotonic()
    root, sim, engine = verified_inputs(deps)
    out.mkdir(exist_ok=True)
    (out / "matches").mkdir(exist_ok=True)
    manifest = out / "manifest.json"
    files = {f: digest(HERE / f) for f in SCRIPTS}
    info: dict
    if manifest.exists():
        info = json.loads(manifest.read_bytes())
        verify(info["files"] == files and info["engine"] == engine, "Cannot resume changed study")
        verify(not (out / "raw.json").exists(), "Already complete")
    else:
        info = dict(revision=revision(HERE), engine=engine, files=files, started=time.time())
        atomic(manifest, info)
    deadline = info["started"] + LIMIT

    def status(stage):
        atomic(
            out / "status.json",
            dict(stage=stage, seconds=time.time() - info["started"], workers=workers),
        )

    try:
        status("initializing")
        verify(time.time() < deadline, "Expired")
        tower = Streak(root)
        prior = [m for p in panel(tower, "prior", 4) for game in p for m in game["rival"]]
        with ExitStack() as stack:
            validator = stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "p18_validate.js"), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            judges = []
            for _ in range(workers):
                j = Judge(deps, prior)
                stack.callback(j.close)
                judges.append(j)
            executor = stack.enter_context(ThreadPoolExecutor(workers))
            guard = Guard([validator, *[j.process for j in judges]], out, deadline - time.time())
            stack.callback(guard.close)
            matches = Matches(
                out / "matches",
                guard,
                judges,
                executor,
                fingerprint([files, engine, judges[0].prior_sha256]),
            )
            sampler = OpenRefinement(root, validator, Box(root).names)
            sampler.presets = prepare(sampler, root)
            restrict_routes(sampler.pool)
            p98_ops.configure(sampler, root)
            rows: list[dict] = []
            for i in range(1, RUNS + 1):
                first = founders(sampler, i)
                rows.extend(dict(run=i, arm=a, candidates=deepcopy(first), rounds=[]) for a in ARMS)
            schedules = {}
            for g in range(ROUNDS):
                status(f"practice-{g + 1}")
                entries = [population(sampler, r, g) for r in rows]
                schedules[g] = {i: panel(tower, f"{i}-round-{g}", 5) for i in range(1, RUNS + 1)}
                update(matches, rows, schedules[g], entries, g)
                atomic(out / f"round-{g + 1}.json", rows)
            status("nominate")
            selection = select(matches, rows, tower)
            atomic(out / "frozen.json", rows)
            status("test")
            tests, scores = confirm(matches, rows, tower)
            guard.check()
            verify(time.time() < deadline and matches.requested == 4608, "Budget or deadline")
            verify(all(digest(HERE / f) == h for f, h in files.items()), "Source drift")
            atomic(out / "schedules.json", dict(practice=schedules, **selection, test=tests))
            raw = dict(
                **info,
                tests=scores,
                requested=matches.requested,
                unique=len(matches.jobs),
                jobs=sorted(matches.jobs),
                prior_sha256=judges[0].prior_sha256,
                rejected=dict(sampler.rejected),
                frozen=digest(out / "frozen.json"),
                schedules=digest(out / "schedules.json"),
                wall=time.monotonic() - start,
            )
            atomic(out / "raw.json", raw)
        status("complete")
    except BaseException:
        status("interrupted")
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=14)
    args = cli.parse_args()
    run(args.deps, args.out, args.workers)

"""P97. Choose teams with the look-ahead player. See experiments/plans/P97.md."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon import tournament
from pokemon.frontier_setup import verified_inputs
from pokemon.p94 import holm, paired
from pokemon.tournament_run import ENTRIES, Worker, entry, request
from pokemon.tournament_teams import candidates

HERE = Path(__file__).parent
HAND = dict(emerald=("core", "iridescence"), gold=("setup", "attack"))  # better one first
SIMPLE = ("estimate", "plan")
ROUNDS = (("first", 40, 3), ("second", 14, 8), ("third", 5, 16))
CLIMBS, LIMIT = 40, 300


class Runs:
    """Climb results saved as they finish, so a stopped run can go on."""

    def __init__(self, deps, out, workers):
        self.out, self.workers = out, [Worker(deps) for _ in range(workers)]
        rows = map(json.loads, out.open()) if out.exists() else ()
        self.wins = {tuple(x["job"]): x["wins"] for x in rows}

    def play(self, spec, jobs, teams):
        """Each job is (game, stage, climb, player, team name)."""
        todo = [j for j in jobs if j not in self.wins][::-1]

        def drive(worker):
            while todo:
                try:
                    job = todo.pop()
                except IndexError:
                    return
                _, stage, climb, player, name = job
                rows = worker.ask(
                    job="run",
                    team=teams[name],
                    player=player,
                    **request(spec, None, f"p97-{stage}-{climb}", LIMIT),
                )
                self.wins[job] = tournament.streak(rows)
                with self.out.open("a") as f:
                    f.write(json.dumps(dict(job=job, wins=self.wins[job])) + "\n")

        with ThreadPoolExecutor(len(self.workers)) as threads:
            list(threads.map(drive, self.workers))

    def mean(self, game, stages, players, name):
        """Mean wins of one team over `stages`, each a (label, climbs) pair."""
        return np.mean(
            [self.wins[game, s, c, p, name] for s, n in stages for c in range(n) for p in players]
        )

    def close(self):
        for worker in self.workers:
            worker.close()


def pool(spec, deps, game):
    """Starting trios by name. The first member leads."""
    sets = candidates(spec, deps, 97)
    hand = [entry(f"{game}-{k}", spec) for k in HAND[game]]
    members = {f"{s}": m for s, m in sets.items()}
    for k, team in zip(HAND[game], hand, strict=True):
        members |= {f"{m['species']}@{k}": m for m in team}
    trios = {}

    def add(names):
        team = [members[n] for n in names]
        try:
            tournament.check_team(spec, team)
        except ValueError:
            return
        if team not in hand:
            trios["/".join(names)] = team

    for k, team in zip(HAND[game], hand, strict=True):
        own = [f"{m['species']}@{k}" for m in team]
        for i in range(3):
            for n in members:
                add([*own[:i], n, *own[i + 1 :]])
    swaps, rng = len(trios), random.Random(f"p97-{game}")
    while len(trios) < swaps + 300:
        add(rng.sample(sorted(members), 3))
    return trios


def find(runs, spec, deps, game):
    trios = pool(spec, deps, game)
    print(game, len(trios), "starting trios", flush=True)
    runs.play(
        spec, [(game, "screen", c, p, t) for t in trios for c in range(4) for p in SIMPLE], trios
    )
    left = sorted(trios, key=lambda t: -runs.mean(game, [("screen", 4)], SIMPLE, t))
    report: dict = dict(started=len(trios), rounds=[])
    seen: list = []
    for stage, teams, climbs in ROUNDS:
        left = left[:teams]
        runs.play(spec, [(game, stage, c, "search", t) for c in range(climbs) for t in left], trios)
        seen = [*seen, (stage, climbs)] if stage != "second" else [(stage, climbs)]
        scores = {t: float(runs.mean(game, seen, ("search",), t)) for t in left}
        left = sorted(left, key=lambda t: -scores[t])
        report["rounds"].append([[t, round(scores[t], 2)] for t in left])
        print(game, stage, report["rounds"][-1][:5], flush=True)
    return report, trios[left[0]]


def final(runs, spec, game):
    names = [HAND[game][0], "found", "found-by-search"]
    teams = {n: entry(f"{game}-{n}", spec) for n in names}
    runs.play(
        spec,
        [
            (game, "final", c, p, n)
            for c in range(CLIMBS)
            for p in ("search", *SIMPLE)
            for n in names
        ],
        teams,
    )


def analyze(runs, games):
    out = dict(mean={}, primary={}, judge={}, simple={})
    for g in games:
        hand = HAND[g][0]

        def wins(player, name, g=g):
            return np.array([runs.wins[g, "final", c, player, name] for c in range(CLIMBS)])

        players = ("search", *SIMPLE)
        names = (hand, "found", "found-by-search")
        out["mean"][g] = {p: {n: float(wins(p, n).mean()) for n in names} for p in players}
        new = wins("search", names[2])
        out["primary"][g] = paired(new - wins("search", hand))
        out["judge"][g] = paired(new - wins("search", "found"))
        out["simple"][g] = {p: paired(wins(p, names[2]) - wins(p, hand)) for p in SIMPLE}
    for part in ("primary", "judge"):
        fixed = holm([out[part][g]["p"] for g in games])
        for g, p in zip(games, fixed, strict=True):
            out[part][g]["corrected"] = p
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True, help="Folder for saved climbs")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    _, _, engine = verified_inputs(args.deps)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = Runs(args.deps, args.out / "rows.jsonl", args.workers)
    try:
        found = {}
        for game in HAND:
            spec = tournament.load(f"{game}-climb")
            found[game], team = find(runs, spec, args.deps, game)
            source = "Found by p97.py with the search player as judge"
            (ENTRIES / f"{game}-found-by-search.json").write_text(
                json.dumps(dict(team=team, source=source), indent=2, ensure_ascii=False) + "\n"
            )
        for game in HAND:
            final(runs, tournament.load(f"{game}-climb"), game)
    finally:
        runs.close()
    result = dict(
        engine=engine,
        found=found,
        analysis=analyze(runs, list(HAND)),
        final={
            g: [[*job[2:], w] for job, w in sorted(runs.wins.items()) if job[:2] == (g, "final")]
            for g in HAND
        },
    )
    (HERE / "results/p97.json").write_text(json.dumps(result, default=float) + "\n")
    print(json.dumps(result["analysis"], indent=1, default=float))

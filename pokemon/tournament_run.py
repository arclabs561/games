"""Enter teams in the shared tournaments.

    uv run --group pokemon python -m pokemon.tournament_run emerald-climb \\
        --team emerald-iridescence --player plan --runs 20 --deps DEPS
"""

import argparse
import json
import random
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pokemon import tournament
from pokemon.frontier_setup import verified_inputs
from pokemon.tournament_opponents import native, reader

HERE = Path(__file__).parent
ENTRIES = HERE / "tournaments/entries"
# "~20" replaces 20% of a player's commands with random legal ones.
# Kakuna is a trained model in its own environment; see results/player-research.md.
PLAYERS = (
    "estimate",
    "estimate~20",
    "gen3",
    "plan",
    "plan~20",
    "search",
    "critic",
    "short",
    "kakuna",
    "kakuna-top",
)


class Worker:
    """One simulator process. Requests and replies are single JSON lines."""

    def __init__(self, deps, *, node="node"):
        deps = Path(deps).expanduser().resolve()
        self.process = subprocess.Popen(
            [
                node,
                # Trials make much short-lived garbage. More room for it means less collecting.
                "--max-semi-space-size=64",
                str(HERE / "tournament_worker.js"),
                str(deps / "showdown/dist/sim"),
                str(deps / "pokeemerald"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def ask(self, **request):
        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Simulator worker closed")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["ok"]

    def close(self):
        self.process.kill()
        self.process.wait()


def entry(name, spec):
    data = json.loads((ENTRIES / f"{name}.json").read_text())
    team = data["league"] if spec["opponents"]["parties"] == "league" else data["team"]
    return tournament.check_team(spec, team)


def words(rng, n):
    return [rng.getrandbits(16) for _ in range(n)]


def request(spec, source, label, limit):
    """Everything one streak needs except the entrant. Same label, same opponents and luck."""
    n = spec["schedule"]["battles"] or limit
    rng = random.Random(f"tournament-{spec['name']}-{label}")
    base = dict(
        rules=spec["rules"]["simulator"],
        turns=spec["rules"]["turns"],
        choices=spec["opponents"]["choices"],
        limit=n,
    )
    if spec["format"] == "climb":
        # Four battle words, one word for ties in the opponent's choices, four team words.
        seeds = [[*words(rng, 4), rng.getrandbits(32), *words(rng, 4)] for _ in range(n)]
        s = spec["schedule"]
        return dict(
            base, seeds=seeds, start=s["start"], rise=s["rise"], banned=spec["teams"]["banned"]
        )
    names = getattr(source, "LEAGUE", None)
    parties = native(spec, source, f"tournament-{spec['name']}-{label}-parties", n)
    # Sets a well-read player could expect here, from other runs of the same public tables.
    others = native(
        spec,
        source,
        f"tournament-{spec['name']}-public-sets",
        700 if spec["schedule"]["battles"] == 0 else n,
    )
    return dict(
        base,
        pool=[m for p in others for m in p],
        poolName=spec["name"],
        battles=[
            dict(
                rival=p,
                seed=words(rng, 4),
                aiSeed=rng.getrandbits(32),
                trainer=names[i % 5] if names else "",
            )
            for i, p in enumerate(parties)
        ],
    )


def enter(spec, deps, entrants, labels, limit=300, workers=4):
    """Play every (team, player) entrant on the same runs. Returns one list of streaks each."""
    source = None if spec["format"] == "climb" else reader(spec["game"], deps)
    schedules = [request(spec, source, label, limit) for label in labels]
    pool = [Worker(deps) for _ in range(workers)]
    try:
        for team, _ in entrants:
            errors = pool[0].ask(job="legal", rules=spec["rules"]["simulator"], team=team)
            if errors:
                raise ValueError(errors)
        jobs = [(e, r) for e in range(len(entrants)) for r in range(len(labels))]

        def drive(worker):
            done = []
            while jobs:
                try:
                    e, r = jobs.pop()
                except IndexError:
                    break
                team, player = entrants[e]
                done.append((e, r, worker.ask(job="run", team=team, player=player, **schedules[r])))
            return done

        with ThreadPoolExecutor(workers) as threads:
            results = [x for part in threads.map(drive, pool) for x in part]
    finally:
        for worker in pool:
            worker.close()
    table: list[list] = [[None] * len(labels) for _ in entrants]
    for e, r, played in results:
        table[e][r] = played
    return table


def robin(spec, deps, teams, player, games, label, workers=4):
    """Every pair of teams meets `games` times from each seat. Both sides use `player`.

    Returns the share of matches won, by row team against column team. A draw or a turn
    limit counts as half a win for each side.
    """
    n = len(teams)
    jobs = [(i, j, g) for i in range(n) for j in range(n) if i != j for g in range(games)]
    pool = [Worker(deps) for _ in range(workers)]

    def drive(worker):
        done = []
        while jobs:
            try:
                i, j, g = jobs.pop()
            except IndexError:
                break
            rng = random.Random(f"tournament-{spec['name']}-{label}-{i}-{j}-{g}")
            played = worker.ask(
                job="play",
                rules=spec["rules"]["simulator"],
                turns=spec["rules"]["turns"],
                choices="entrant",
                player=player,
                rivalPlayer=player,
                team=teams[i],
                rival=teams[j],
                seed=words(rng, 4),
                aiSeed=rng.getrandbits(32),
            )
            done.append((i, j, {"p1": 1.0, "p2": 0.0}.get(played["winner"], 0.5)))
        return done

    try:
        with ThreadPoolExecutor(workers) as threads:
            results = [x for part in threads.map(drive, pool) for x in part]
    finally:
        for worker in pool:
            worker.close()
    share = [[0.0] * n for _ in range(n)]
    for i, j, won in results:
        share[i][j] += won / (2 * games)
        share[j][i] += (1 - won) / (2 * games)
    return share


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tournament", choices=[n for n in tournament.names() if not n.endswith("robin")]
    )
    cli.add_argument("--team", action="append", required=True)
    cli.add_argument("--player", action="append", choices=PLAYERS, required=True)
    cli.add_argument("--runs", type=int, default=20)
    cli.add_argument(
        "--limit", type=int, default=300, help="Stop a streak that is still alive here"
    )
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--label", default="practice")
    cli.add_argument("--deps", type=Path, required=True)
    args = cli.parse_args()
    verified_inputs(args.deps)
    spec = tournament.load(args.tournament)
    pairs = [(t, p) for t in args.team for p in args.player]
    table = enter(
        spec,
        args.deps,
        [(entry(t, spec), p) for t, p in pairs],
        [f"{args.label}-{i}" for i in range(args.runs)],
        args.limit,
        args.workers,
    )
    for (team, player), runs in zip(pairs, table, strict=True):
        wins = [tournament.streak(r) for r in runs]
        capped = sum(r[-1]["capped"] for r in runs)
        turns = statistics.mean(b["turns"] for r in runs for b in r)
        print(
            f"{team:24} {player:9} mean {statistics.mean(wins):6.1f}  median {statistics.median(wins):5}  max {max(wins):4}  turn-limit {capped}  turns/battle {turns:.0f}"
        )

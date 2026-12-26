"""Judge evolved teams against strong opponents that no team search met.

python -m pokemon.evolve.exam PLAYER.js RUN... [--workers N] [--field DIR]

The opponents are teams that real players won with and the best teams of P110's separate
searches. Half of them choose each run's best teams, and the other half test those. A random
team is a weak opponent: once a search beats nearly all of them, they no longer tell teams apart.
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

from pokemon import p110
from pokemon.evolve import battles

FIELD = Path.home() / "Data/Pokemon/runs/p110/run1/field.jsonl"
PICK = 8


def strong(game: str, field: Path = FIELD, count: int = 64) -> list[tuple[str, list]]:
    """Strong opponents as (source, team). Teams from one source are alike and stay together."""
    pool, worker = p110.Pool(game), p110.Worker(battles.DEPS)
    try:
        out = [(f"human-{name}", team) for name, team in p110.human(pool, worker)]
    finally:
        worker.close()
    rows = [r for x in field.open() for r in [json.loads(x)] if r["job"][0] == game]
    each = max(1, count // len(rows))
    return out + [
        (f"search-{k}", pool.team(t)) for k, r in enumerate(rows) for t in r["best"][:each]
    ]


def halves(rivals: list, rng) -> tuple[list, list]:
    """Split by source, so that no source is on both sides. Humans and searches split evenly."""
    sides: tuple[list, list] = ([], [])
    for kind in ("human", "search"):
        names = sorted({n for n, _ in rivals if n.startswith(kind)})
        first = {names[i] for i in rng.permutation(len(names))[: len(names) // 2]}
        for r in rivals:
            if r[0].startswith(kind):
                sides[r[0] not in first].append(r)
    return sides


def rates(workers, rules: str, player: str, teams: list, rivals: list, repeats: int, rng):
    """Win rate of each team (row) against each rival (column). Both sides get the same luck."""
    seeds = rng.integers(0, 65536, (len(rivals), repeats, 4)).tolist()
    games = [
        g
        for a in teams
        for (_, b), row in zip(rivals, seeds, strict=True)
        for s in row
        for g in (dict(team=a, rival=b, seed=s), dict(team=b, rival=a, seed=s))
    ]
    asks = [
        dict(job="match", rules=rules, turns=300, player=player, against=player,
             games=games[k : k + 40])
        for k in range(0, len(games), 40)
    ]  # fmt: skip
    replies = workers.ask(asks)
    if bad := [r["error"] for r in replies if "error" in r]:
        raise RuntimeError(bad[0])
    won = np.array([g[0] for r in replies for g in r["ok"]])
    won = won.reshape(len(teams), len(rivals), repeats, 2)
    return ((won[..., 0] + 1 - won[..., 1]) / 2).mean(2)


def spread(table, sources: list, rng, draws: int = 4000):
    """Mean win rate after drawing teams and opposing sources again. Humans and searches count
    equally, however many teams each has."""
    kinds = []
    for kind in ("human", "search"):
        names = sorted({n for n in sources if n.startswith(kind)})
        kinds.append(np.array([table[:, [s == n for s in sources]].mean(1) for n in names]))
    out = []
    for _ in range(draws):
        t = rng.integers(0, len(table), len(table))
        out.append(np.mean([k[rng.integers(0, len(k), len(k))][:, t].mean() for k in kinds]))
    return np.mean([k.mean() for k in kinds]), np.array(out)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("player", type=Path)
    a.add_argument("runs", type=Path, nargs="+")
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--field", type=Path, default=FIELD)
    q = a.parse_args()
    workers = battles.Workers(q.player.resolve().parent, q.workers)
    player, report = str(q.player.resolve()), {}
    for game in battles.GAMES:
        choose, test = halves(strong(game, q.field), np.random.default_rng(130))
        for run in q.runs:
            t = pickle.loads((run / "state.pkl").read_bytes())["teams"][game]
            rules, teams = t.pool.spec["rules"]["simulator"], [t.pool.team(x) for x in t.now]
            rng = np.random.default_rng(1)  # The same luck for every run.
            first = rates(workers, rules, player, teams, choose, 2, rng)
            value, _ = spread(first, [n for n, _ in choose], rng, 1)
            by_team = [spread(r[None], [n for n, _ in choose], rng, 1)[0] for r in first]
            best = np.argsort(by_team)[::-1][:PICK]
            rng = np.random.default_rng(2)
            table = rates(workers, rules, player, [teams[i] for i in best], test, 4, rng)
            mean, draws = spread(table, [n for n, _ in test], rng)
            low, high = np.quantile(draws, [0.025, 0.975])
            report[f"{run.name}/{game}"] = dict(
                teams=[teams[i] for i in best], all=round(float(value), 4),
                best=round(float(mean), 4), low=round(float(low), 4), high=round(float(high), 4),
            )  # fmt: skip
            print(run.name, game, f"all {value:.1%}, best {mean:.1%} [{low:.1%}, {high:.1%}]")
    print(json.dumps(report))


if __name__ == "__main__":
    os.nice(19)
    main()

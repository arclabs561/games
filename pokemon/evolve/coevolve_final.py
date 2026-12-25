"""P126's final tests, run once: python -m pokemon.evolve.coevolve_final GENES BOTH P110_RUN OUT.json"""

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from pokemon import p110
from pokemon.evolve import battles, coevolve
from pokemon.evolve.final import by_trio
from pokemon.evolve.rounds import RUN, rows
from pokemon.p110_report import holm

COUNT = 1000  # Matchups per game.
RETEST = 100  # Matchups per game and opponent.


def champion(run: Path, workers, teams: dict) -> tuple[str, dict]:
    """The winner of a retest among the five best players of a run.

    The highest score of hundreds is partly luck, so new battles choose between the leaders.
    """
    state = pickle.loads((run / "state.pkl").read_bytes())
    world = state["world"]
    values, weights, _ = coevolve.judge(np.random.default_rng(126), world)

    def path(i):
        return world.players[i].get("old") or str(run / f"players/{i}.js")

    best = sorted(coevolve.made(world), key=lambda i: -values[i])[:5]
    rivals = {path(int(i)) for i in np.argsort(-weights)[:8]} | set(coevolve.ANCHORS)
    found = battles.score(
        workers, {path(i): path(i) for i in best}, teams, "train", tuple(sorted(rivals)), RETEST,
        "p126-retest",
    )  # fmt: skip
    for name, r in found.items():
        if r["error"]:
            raise RuntimeError(f"{name}: {r['error']}")
    # Against itself a player wins exactly half. Leaving that out would give the best player
    # easier opponents than the others get.
    again = {
        n: np.mean([0.5 if rival == n else np.mean(v) for (_, rival), v in r["scores"].items()])
        for n, r in found.items()
    }
    return max(again, key=lambda n: again[n]), {n: round(float(x), 4) for n, x in again.items()}


def summary(draws: np.ndarray, mean: float, null: float) -> dict:
    low, high = np.quantile(draws, [0.025, 0.975])
    p = min(1.0, 2 * min((draws <= null).mean(), (draws >= null).mean()) + 2 / len(draws))
    return dict(mean=float(mean), low=float(low), high=float(high), p=float(p))


def duel(workers, teams: dict, a: str, b: str, label: str) -> dict:
    """How often `a` beats `b`, each game counting equally."""
    parts = {}
    for game, t in teams.items():
        found = battles.score(workers, {"a": a}, {game: t}, "choose", (b,), COUNT, label)["a"]
        if found["error"]:
            raise RuntimeError(found["error"])
        games = battles.matchups(t["choose"], COUNT, f"{label}-{game}-{b}")
        parts[game] = by_trio(t["choose"], games, found["scores"][game, b])
    out = {g: summary(x["draws"], x["mean"], 0.5) for g, x in parts.items()}
    both = np.mean([x["draws"] for x in parts.values()], 0)
    return summary(both, np.mean([x["mean"] for x in parts.values()]), 0.5) | dict(games=out)


def team_gap(both: Path, old: Path) -> dict:
    """The co-evolved team minus the one-player search's team, on fields neither search saw."""
    named, field = json.loads((old / "name.json").read_text()), {}
    rng, draws, means, cells = np.random.default_rng(126), [], [], {}
    for g in battles.GAMES:
        pool = p110.Pool(g)
        field = {
            tuple(sorted(t)): t
            for x in (old / "field.jsonl").open()
            for r in [json.loads(x)]
            if r["job"][0] == g
            for t in r["best"]
        }
        worker = p110.Worker(battles.DEPS)
        people = [t for _, t in p110.human(pool, worker)]
        worker.close()
        picks = [json.loads((both / f"teams-{g}.json").read_text())[0], named[g]["swift"]]
        for name, rivals in (
            ("evolved", [pool.team(t) for t in field.values()]),
            ("human", people),
        ):
            found = []
            for player in ("plan", "estimate", "gen3"):
                x = p110.rates(
                    pool, [pool.team(t) for t in picks], rivals, player, 2, f"p126-{name}", 3
                )
                cells[f"{g}/{name}/{player}"] = x.mean(1).round(4).tolist()
                found.append(x[0] - x[1])
            gap = np.mean(found, 0)
            means.append(gap.mean())
            draws.append(gap[rng.integers(0, len(gap), (10000, len(gap)))].mean(1))
    return summary(np.mean(draws, 0), np.mean(means), 0) | dict(cells=cells)


def main() -> None:
    genes, both, old, out = map(Path, sys.argv[1:])
    if out.exists():
        raise SystemExit("The final tests were already run")
    teams = {g: battles.splits(g) for g in battles.GAMES}
    past = str(RUN / f"programs/{rows('chosen.json')['final']}.js")
    workers = battles.Workers(both.parent)
    best, again = champion(both, workers, teams)
    other, others = champion(genes, workers, teams)
    # Programs outside this run's folder have to be readable too.
    copy = both.parent / "past.js"
    copy.write_bytes(Path(past).read_bytes())
    tests = dict(
        player_over_past=duel(workers, teams, best, str(copy), "p126-past"),
        player_over_genes=duel(workers, teams, best, other, "p126-genes"),
        team_over_past=team_gap(both, old),
    )
    holm(tests)
    tests["champions"] = dict(both=best, genes=other, retest=dict(both=again, genes=others))
    out.write_text(json.dumps(tests, indent=1) + "\n")
    print(json.dumps(tests, indent=1))


if __name__ == "__main__":
    os.nice(19)
    main()

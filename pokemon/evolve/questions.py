"""The best team under a condition, such as "with Skarmory" or "no two members share a type", or under none (`{}`).

python -m pokemon.evolve.questions RUN GAME '{"types": ["Water"], "legendaries": 0}'

The conditions are those of `tournament_teams.QUESTION`. Teams that meet the condition play the teams that evolve freely,
with the run's leaders as players. All results go to one table, so an answer starts from what the run knows about each member.
In every cycle, `bank.py` asks for the best team of each game and for one under a random condition. That also gives rarely used members some battles.
"""

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from pokemon.evolve import battles
from pokemon.evolve.coevolve import Pilots, Teams, World
from pokemon.search_design import SIZE, fit
from pokemon.tournament_run import Worker
from pokemon.tournament_teams import allowed, ask, member

# Rounds of SIZE battles, the teams that reach the final, and the contests of each there and of the winner afterwards.
ROUNDS, FINAL, CONTESTS = 8, 8, 100


def known(t: Teams) -> list[dict]:
    """Types, stats and rarity of each member of the pool."""
    worker = Worker(battles.DEPS)
    try:
        facts = worker.ask(job="facts", rules=t.pool.spec["rules"]["simulator"], species=sorted(set(t.pool.names)))  # fmt: skip
    finally:
        worker.close()
    return [dict(facts[n], name=n) for n in t.pool.names]


def invent(rng, facts: list[dict]) -> dict:
    """A random question that a person might ask."""
    names, types = [x["name"] for x in facts], sorted({y for x in facts for y in x["types"]})
    return [
        dict(include=[str(rng.choice(names))]),
        dict(types=[str(x) for x in rng.choice(types, 2, replace=False)]),
        dict(distinct_types=True, legendaries=0),
        dict(most_stats=int(np.quantile([x["stats"] for x in facts], rng.uniform(0.3, 0.8)))),
    ][rng.integers(4)]


def fill(question: dict, facts: list[dict], order) -> tuple | None:
    """The first team in this order of members that meets the condition.

    A part of an allowed team is allowed too, apart from the members that must be there. So those go in first.
    """
    free, by_name = question | dict(include=[]), {x["name"]: x for x in facts}
    team = [next(int(i) for i in order if facts[i]["name"] == n) for n in question["include"]]
    for i in order:
        names = [facts[k]["name"] for k in [*team, i]]
        if len(team) < 3 and len(set(names)) == len(names) and allowed(free, names, by_name):
            team.append(int(i))
    whole = len(team) == 3 and allowed(question, [facts[k]["name"] for k in team], by_name)
    return tuple(sorted(team)) if whole else None


def answer(world: World, rng, t: Teams, weights, number: int, question: dict) -> dict:
    """Search for the best team that meets the condition, and measure it in new contests."""
    asked, question = question, ask(question)
    facts, pilots = known(t), Pilots(world, t, weights, number)
    names = {x["name"] for x in facts}
    if missing := set(question["include"]) - names:
        raise ValueError(f"No set for {sorted(missing)}")
    if not any(member(question, x["name"], x) for x in facts):
        raise ValueError("No member meets this condition")

    def draw(count, sure=False):
        """Teams of the best members, after drawing each member's score with its uncertainty."""
        w, cov = fit(t.n, t.log, kin=t.pool.kin)
        teams: dict = {}
        for k in range(20 * count):
            # The last draws spread wider, so that small fields fill up as well.
            scores = rng.multivariate_normal(w, cov * (1 + k / count), method="cholesky")
            if (x := fill(question, facts, np.argsort(-scores))) is not None:
                teams[x] = w[list(x)].sum()
            if len(teams) == count and not sure:
                break
        if not teams:
            raise ValueError("No team meets this condition")
        return np.array(sorted(teams, key=lambda x: -teams[x])[:count])

    def contests(teams, count):
        """Each team against the same freely evolved teams, on both sides."""
        foes = t.now[rng.integers(len(t.now), size=count)]
        a, b = np.repeat(teams, count, axis=0), np.tile(foes, (len(teams), 1))
        won = pilots.play(rng, a, b).astype(float) + ~pilots.play(rng, b, a)
        return won.reshape(len(teams), count) / 2

    for _ in range(ROUNDS):
        a = draw(SIZE)
        b = t.now[rng.integers(len(t.now), size=len(a))]
        t.log.append((a, b, pilots.play(rng, a, b)))
    final = draw(FINAL, sure=True)
    # The winner of the final was partly lucky there, so its result comes from new contests.
    best = final[contests(final, CONTESTS).mean(1).argmax()]
    won = contests(best[None], 4 * CONTESTS)[0]
    return dict(cycle=number, game=t.pool.game, question=asked, team=[t.pool.names[i] for i in best],
                won=round(100 * float(won.mean()), 1), error=round(100 * float(won.std(ddof=1)) / len(won) ** 0.5, 1))  # fmt: skip


def main() -> None:
    os.nice(19)
    out, game, question = Path(sys.argv[1]).resolve(), sys.argv[2], json.loads(sys.argv[3])
    s = pickle.loads((out / "state.pkl").read_bytes())
    world = s["world"]
    # The run goes on elsewhere, so nothing is written down here.
    world.out, world.keep, world.workers = out, lambda rows: None, battles.Workers(out, 3)
    weights = np.zeros(len(world.players))
    weights[list(s["leaders"].values())] = 1 / len(s["leaders"])
    rng = np.random.default_rng([139, *game.encode()])
    print(json.dumps(answer(world, rng, s["teams"][game], weights, s["cycle"], question)))


if __name__ == "__main__":
    main()

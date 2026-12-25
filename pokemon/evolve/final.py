"""P121 after the rounds: choose the final program, then test it once.

python -m pokemon.evolve.final choose | test | lessons
"""

import itertools
import json
import os
import random
import sys
from statistics import fmean

import numpy as np

from pokemon.evolve import battles
from pokemon.evolve.rounds import AGAINST, RUN, rows, save, size, table


def programs() -> list[str]:
    names = ["gen0"]
    for n in range(1, 6):
        names += [x for x in rows(f"round{n}.json")["next"] if x not in names]
    return names


def path(name: str):
    return RUN / f"programs/{name}.js"


def choose() -> None:
    teams = {g: battles.splits(g) for g in battles.GAMES}
    workers = battles.Workers(RUN / "programs")
    names = programs()
    result = {
        n: table(r)
        for n, r in battles.score(
            workers, {n: path(n) for n in names}, teams, "choose", AGAINST, 1000, "p121-choose"
        ).items()
    }
    ranked = sorted(
        (n for n in names if result[n]["score"] is not None), key=lambda n: -result[n]["score"]
    )
    save(
        "chosen.json", dict(final=ranked[0], sizes={n: size(path(n)) for n in names}, scores=result)
    )
    for n in ranked:
        print(n, f"{100 * result[n]['score']:.2f}", "size", size(path(n)))


def by_trio(teams: list, games: list, scores: list, draws: int = 10000) -> dict:
    """Win rate with an interval that resamples trios, because each one plays many matchups."""
    index = {json.dumps(t, sort_keys=True): i for i, t in enumerate(teams)}
    pairs = np.array(
        [[index[json.dumps(g[k], sort_keys=True)] for k in ("team", "rival")] for g in games[::2]]
    )
    values, rng = np.array(scores), np.random.default_rng(121)
    # A resample that draws a trio twice counts its matchups twice.
    counts = rng.multinomial(len(teams), np.full(len(teams), 1 / len(teams)), size=draws)
    weight = counts[:, pairs[:, 0]] * counts[:, pairs[:, 1]]
    return dict(mean=float(values.mean()), draws=(weight @ values) / weight.sum(axis=1))


def summary(draws: np.ndarray, mean: float, null: float) -> dict:
    low, high = np.quantile(draws, [0.025, 0.975])
    p = 2 * min((draws <= null).mean(), (draws >= null).mean())
    return dict(
        mean=round(mean, 4),
        low=round(float(low), 4),
        high=round(float(high), 4),
        p=max(float(p), 2 / len(draws)),
    )


def test() -> None:
    if (RUN / "test.json").exists():
        raise SystemExit("The test trios were already read; see test.json")
    final = rows("chosen.json")["final"]
    teams = {g: battles.splits(g) for g in battles.GAMES}
    workers = battles.Workers(RUN / "programs")
    play = {"final": path(final), "gen0": path("gen0")}
    out: dict = dict(final=final, primary={}, others={}, generated={})
    result = battles.score(workers, play, teams, "test", AGAINST, 2000, "p121-test")
    for n, r in result.items():
        if r["error"]:
            raise RuntimeError(f"{n}: {r['error']}")
    parts = {}
    for game in battles.GAMES:
        for rival in AGAINST:
            games = battles.matchups(teams[game]["test"], 2000, f"p121-test-{game}-{rival}")
            cell = {
                n: by_trio(teams[game]["test"], games, r["scores"][game, rival])
                for n, r in result.items()
            }
            parts[game, rival] = cell
            out["others"][f"{game}/{rival}"] = dict(
                final=summary(cell["final"]["draws"], cell["final"]["mean"], 0.5),
                gen0=summary(cell["gen0"]["draws"], cell["gen0"]["mean"], 0.5),
                gain=summary(
                    cell["final"]["draws"] - cell["gen0"]["draws"],
                    cell["final"]["mean"] - cell["gen0"]["mean"],
                    0.0,
                ),
            )
    both = [parts[g, "plan"]["final"] for g in battles.GAMES]
    out["primary"] = summary(sum(x["draws"] for x in both) / 2, fmean(x["mean"] for x in both), 0.5)
    fresh = {}
    for game in battles.GAMES:
        rng = random.Random(f"p121-generated-{game}")
        seeds = [[rng.getrandbits(16) for _ in range(4)] for _ in range(300)]
        made = workers.ask([dict(job="generated", rules=teams[game]["rules"], seeds=seeds)])[0][
            "ok"
        ]
        fresh[game] = dict(rules=teams[game]["rules"], test=[t for t in made if len(t) == 3])
    result = battles.score(workers, play, fresh, "test", AGAINST, 1000, "p121-generated")
    out["generated"] = {n: table(r) for n, r in result.items()}
    save("test.json", out)
    print(json.dumps(out, indent=1))


def lessons() -> None:
    """Primary 2: what seeing the parent's mistakes adds, by parent pair."""
    pairs = []
    for n in range(1, 6):
        r = rows(f"round{n}.json")
        fresh = {k: v["score"] for k, v in r["screen"].items() if k.startswith(f"r{n}/")}
        worst = min(v for v in fresh.values() if v is not None)
        for i, parent in enumerate(r["parents"]):
            mean = {
                a: fmean(fresh.get(f"r{n}/{i}-{a}/{k}") or worst for k in range(1, 6))
                for a in ("lessons", "none")
            }
            pairs.append(
                dict(
                    round=n,
                    parent=parent,
                    **{a: round(m - r["screen"][parent]["score"], 5) for a, m in mean.items()},
                )
            )

    def flip(rows_):
        d = [p["lessons"] - p["none"] for p in rows_]
        total = abs(sum(d))
        signs = list(itertools.product((1, -1), repeat=len(d)))
        return dict(
            mean=fmean(d),
            p=sum(
                abs(sum(s * x for s, x in zip(q, d, strict=True))) >= total - 1e-12 for q in signs
            )
            / len(signs),
        )

    out = dict(pairs=pairs, all=flip(pairs), later=flip([p for p in pairs if p["round"] > 1]))
    save("lessons-test.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.nice(19)
    dict(choose=choose, test=test, lessons=lessons)[sys.argv[1]]()

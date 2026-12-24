"""Learn to judge positions from battles between simple players on generated teams.

Collect: python -m pokemon.critic collect --deps DEPS --out FILE --battles N
Fit:     python -m pokemon.critic fit --data FILE --out pokemon/critic.json
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon import tournament
from pokemon.tournament_run import Worker, words

PLAYERS = ("plan", "estimate", "plan~20", "estimate~20")


def collect(name, deps, battles, label, workers=2, keep=6, team=None):
    """Random players, random teams, levels up to 15 apart. Positions keep their battle's number."""
    spec, jobs = tournament.load(name), list(range(battles))
    pool = [Worker(deps) for _ in range(workers)]

    def drive(worker):
        done = []
        while jobs:
            try:
                i = jobs.pop()
            except IndexError:
                break
            rng = random.Random(f"critic-{name}-{label}-{i}")
            gap = rng.randint(-15, 15)
            reply = worker.ask(
                job="positions",
                rules=spec["rules"]["simulator"],
                turns=150,
                banned=spec["teams"]["banned"],
                team=team,
                words=words(rng, 8),
                levels=[50, 50 + gap],
                seed=words(rng, 4),
                aiSeed=rng.getrandbits(32),
                player=rng.choice(PLAYERS),
                rivalPlayer=rng.choice(PLAYERS),
                keep=keep,
            )
            done += [(i, turn, reply["won"], hand, a, z) for turn, a, z, hand in reply["some"]]
        return done

    try:
        with ThreadPoolExecutor(workers) as threads:
            rows = [x for part in threads.map(drive, pool) for x in part]
    finally:
        for worker in pool:
            worker.close()
    battle, turn, won, hand, a, z = zip(*rows, strict=True)
    return dict(
        battle=np.array(battle),
        turn=np.array(turn),
        won=np.array(won, float),
        hand=np.array(hand, float),
        mine=np.array(a, np.float32),
        theirs=np.array(z, np.float32),
    )


def fit(d, width=24, epochs=60, decay=1e-3, seed=0):
    """score(mine, theirs) - score(theirs, mine) through one hidden layer, by Adam."""
    rng = np.random.default_rng(seed)
    a, z, y = np.hstack([d["mine"], d["theirs"]]), np.hstack([d["theirs"], d["mine"]]), d["won"]
    p = [rng.normal(0, 0.1, (a.shape[1], width)), np.zeros(width), rng.normal(0, 0.1, width)]
    m, v, step = [0 * x for x in p], [0 * x for x in p], 0
    for epoch in range(epochs):
        rate = 0.003 * (1 - epoch / epochs)
        for rows in np.array_split(rng.permutation(len(y)), max(1, len(y) // 256)):
            ha, hz = a[rows] @ p[0] + p[1], z[rows] @ p[0] + p[1]
            ra, rz = np.maximum(ha, 0), np.maximum(hz, 0)
            off = (1 / (1 + np.exp((rz - ra) @ p[2])) - y[rows])[:, None] / len(rows)
            da, dz = off * p[2] * (ha > 0), -off * p[2] * (hz > 0)
            grads = [
                a[rows].T @ da + z[rows].T @ dz + decay * p[0],
                (da + dz).sum(0),
                ((ra - rz) * off).sum(0) + decay * p[2],
            ]
            step += 1
            for k, g in enumerate(grads):
                m[k], v[k] = 0.9 * m[k] + 0.1 * g, 0.999 * v[k] + 0.001 * g * g
                p[k] -= rate * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
    return p


def predict(p, d):
    score = lambda x: np.maximum(x @ p[0] + p[1], 0) @ p[2]  # noqa: E731
    a, z = d["mine"], d["theirs"]
    return 1 / (1 + np.exp(score(np.hstack([z, a])) - score(np.hstack([a, z]))))


def grade(q, d):
    """Mean squared error, log loss, and how often the favorite won, over decided battles."""
    q, y = np.clip(q, 1e-3, 1 - 1e-3), d["won"]
    sure = y != 0.5
    return dict(
        squared=float(((q - y) ** 2).mean()),
        log=float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()),
        right=float(((q > 0.5) == (y > 0.5))[sure].mean()),
    )


def part(d, keep):
    return {k: v[keep] for k, v in d.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("collect", "fit"))
    cli.add_argument("--tournament", default="emerald-climb")
    cli.add_argument("--deps", type=Path)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--battles", type=int, default=1000)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--label", default="train")
    args = cli.parse_args()
    if args.step == "collect":
        got = collect(args.tournament, args.deps, args.battles, args.label, args.workers)
        np.savez_compressed(args.out, **got)
        print(len(got["won"]), "positions; share won", got["won"].mean().round(3))
    else:
        d = dict(np.load(args.data))
        test = d["battle"] % 5 == 0
        p, held = fit(part(d, ~test)), part(d, test)
        print("held-out battles:", len(set(held["battle"])))
        print("hand value", grade(held["hand"], held))
        print("critic    ", grade(predict(p, held), held))
        args.out.write_text(
            json.dumps(
                dict(
                    w1=p[0].round(5).tolist(), b1=p[1].round(5).tolist(), w2=p[2].round(5).tolist()
                )
            )
            + "\n"
        )

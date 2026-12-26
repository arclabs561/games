"""Simulate ways to search for a team before paying for real battles.

Teams are three of 100 made-up members. A team's strength adds up its members and
pairs, and a cyclic part lets A beat B, B beat C and C beat A. The cyclic part is sized
from the 15-team tables of P48. No real battle is played.

    python -m pokemon.search_design --runs 80
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"
SIZE, FINAL = 32, 320
METHODS = dict(
    knockout=31, four_knockouts=124, league=32, members=32, mixed=31, random=32, outsiders=32
)
ALIKE = 0.8  # How far two builds of one species are expected to share their strength.
CYCLE = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], float)


def chance(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def matchups():
    """Spread of overall strength and of matchups in P48, in log odds, with noise removed."""
    out = []
    for g in json.loads((RESULTS / "p48.json").read_bytes())["generations"]:
        wins = np.array(g["matrix"], float) * 32
        n, upper = len(wins), np.triu_indices(len(wins), 1)
        odds = np.log((wins + 0.5) / (32.5 - wins))
        odds = (odds - odds.T) / 2
        rest = odds - (odds.mean(1)[:, None] - odds.mean(1)[None])
        noise = (1 / (wins + 0.5) + 1 / (32.5 - wins))[upper].mean()
        spread = (rest[upper] ** 2).sum() / ((n - 1) * (n - 2) / 2) - noise
        out.append(
            dict(
                generation=g["generation"],
                strength=round(float(odds.mean(1).std(ddof=1)), 2),
                matchup=round(float(max(0, spread) ** 0.5), 2),
            )
        )
    return out


class World:
    def __init__(self, rng, matchup, members=100):
        self.n, self.rng = members, rng
        # Each member's species. Random swaps pick a species, and use its first set.
        self.kin = np.arange(members)
        self.member = rng.normal(0, 0.6, members)
        pair = np.triu(rng.normal(0, 0.3, (members, members)), 1)
        self.pair = pair + pair.T
        self.style = rng.normal(0, 1, (members, 4))
        self.cyclic = matchup / 5.3  # gives strong teams about this spread in log odds
        pool = self.draw(rng, 4000)
        self.strong = pool[np.argsort(-self.strength(pool))[:80]]

    def draw(self, rng, k):
        return np.array([rng.choice(self.n, 3, replace=False) for _ in range(k)])

    def strength(self, t):
        a, b, c = t.T
        return self.member[t].sum(1) + self.pair[a, b] + self.pair[a, c] + self.pair[b, c]

    def beats(self, a, b):
        style = np.einsum("ij,jk,ik->i", self.style[a].sum(1), CYCLE, self.style[b].sum(1))
        return chance(self.strength(a) - self.strength(b) + self.cyclic * style)

    def play(self, rng, a, b):
        return rng.random(len(a)) < self.beats(a, b)

    def field_rate(self, team):
        """True chance of beating a random strong team."""
        return self.beats(np.repeat(team[None], len(self.strong), 0), self.strong).mean()


def fit(n, log, steps=8, kin=None):
    """Bradley-Terry scores that add over members, with their uncertainty.

    `kin` gives each member's species. Two builds of one species then start out alike, so a new
    build is judged by its relatives until it has battles of its own.
    """
    a, b, y = (np.concatenate([x[k] for x in log]) for k in range(3))
    x, row = np.zeros((len(y), n)), np.arange(len(y))
    for k in range(3):
        np.add.at(x, (row, a[:, k]), 1)
        np.add.at(x, (row, b[:, k]), -1)
    prior = np.eye(n)
    if kin is not None and len(set(kin)) < n:
        prior = np.linalg.inv(np.where(np.equal.outer(kin, kin), ALIKE, 0) + (1 - ALIKE) * prior)
    w, h = np.zeros(n), prior
    for _ in range(steps):
        p = chance(x @ w)
        h = x.T @ (x * (p * (1 - p))[:, None]) + prior
        w = w + np.linalg.solve(h, x.T @ (y - p) - prior @ w)
    return w, np.linalg.inv(h)


def knockout(world, rng, teams, log):
    depth, left = np.zeros(SIZE), rng.permutation(SIZE)
    while len(left) > 1:
        a, b = left[::2], left[1::2]
        won = world.play(rng, teams[a], teams[b])
        log.append((teams[a], teams[b], won))
        left = np.where(won, a, b)
        depth[left] += 1
    return depth


def league(world, rng, teams, log, outsiders=None):
    """Two rounds inside the population, or one battle each against fixed outsiders."""
    wins = np.zeros(SIZE)
    if outsiders is not None:
        rivals = outsiders[rng.integers(len(outsiders), size=SIZE)]
        wins += (won := world.play(rng, teams, rivals))
        log.append((teams, rivals, won))
        return wins
    for _ in range(2):
        a, b = np.split(rng.permutation(SIZE), 2)
        won = world.play(rng, teams[a], teams[b])
        log.append((teams[a], teams[b], won))
        wins[a] += won
        wins[b] += ~won
    return wins


def breed(world, rng, teams, score):
    """Keep two, then mate winners of three-way contests and change a member one time in three."""
    score = score + rng.random(SIZE) * 1e-3
    out = [teams[i] for i in np.argsort(-score)[:2]]
    seen = {tuple(sorted(t)) for t in out}

    def parent():
        c = rng.choice(SIZE, 3, replace=False)
        return teams[c[np.argmax(score[c])]]

    while len(out) < SIZE:
        child = np.where(rng.random(3) < 0.5, parent(), rng.permutation(parent()))
        if rng.random() < 1 / 3:
            child[rng.integers(3)] = rng.integers(world.kin.max() + 1)
        if rng.random() < 0.02:
            child = world.draw(rng, 1)[0]
        key = tuple(sorted(child))
        if len(set(world.kin[child])) == 3 and key not in seen:
            seen.add(key)
            out.append(child)
    return np.array(out)


def by_members(world, rng, log, count):
    """Best sums after drawing the member scores with their uncertainty."""
    w, cov = fit(world.n, log, kin=world.kin)
    out: dict[tuple, np.ndarray] = {}
    while len(out) < count:
        order = np.argsort(-rng.multivariate_normal(w, cov, method="cholesky"))
        t = order[np.sort(np.unique(world.kin[order], return_index=True)[1])[:3]]
        if rng.random() < 1 / 3 or tuple(sorted(t)) in out:
            t = t.copy()
            t[rng.integers(3)] = rng.integers(world.kin.max() + 1)
        if len(set(world.kin[t])) == 3:
            out.setdefault(tuple(sorted(t)), t)
    return list(out.values())


def search(method, world, rng, battles):
    """Spend `battles`, then let the 8 best member sums play off. Returns the pick."""
    teams, log, champions = world.draw(rng, SIZE), [], []
    outsiders = world.draw(rng, 64) if method == "outsiders" else None
    for _ in range(battles // METHODS[method]):
        if method in ("knockout", "mixed"):
            score = knockout(world, rng, teams, log)
        elif method == "four_knockouts":
            score = sum(knockout(world, rng, teams, log) for _ in range(4))
        else:
            score = league(world, rng, teams, log, outsiders)
        champions.append(teams[np.argmax(score)])
        if method == "random":
            teams = world.draw(rng, SIZE)
        elif method == "members":
            teams = np.array(by_members(world, rng, log, SIZE))
        else:
            teams = breed(world, rng, teams, score)
            if method == "mixed":
                teams[-12:] = by_members(world, rng, log, 12)
    w, _ = fit(world.n, log)
    tried = np.unique(np.sort(np.concatenate([x for a, b, _ in log for x in (a, b)]), 1), axis=0)
    last = tried[np.argsort(-w[tried].sum(1))[:8]]
    rivals, each = np.concatenate([last, champions[-8:]]), FINAL // 8
    wins = [
        world.play(
            rng, np.repeat(t[None], each, 0), rivals[rng.integers(len(rivals), size=each)]
        ).sum()
        for t in last
    ]
    return champions[-1], last[np.argmax(wins)]


def one(job):
    seed, matchup, battles = job
    world = World(np.random.default_rng([seed, 1]), matchup)
    return [
        [
            world.field_rate(t)
            for t in search(m, world, np.random.default_rng([seed, 2, k]), battles)
        ]
        for k, m in enumerate(METHODS)
    ]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--runs", type=int, default=80)
    a.add_argument("--workers", type=int, default=5)
    a.add_argument("--out", type=Path, default=RESULTS / "search-design.json")
    args = a.parse_args()
    cells = [(1.9, b) for b in (160, 320, 640, 1280, 2560, 5120)]
    cells += [(1.0, 1280), (3.8, 1280)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for matchup, battles in cells:
            jobs = [(s, matchup, battles) for s in range(args.runs)]
            x = 100 * np.array(list(pool.map(one, jobs, chunksize=2)))
            world = World(np.random.default_rng([0, 1]), matchup)
            style = world.style[world.strong].sum(1)
            spread = world.cyclic * (style @ CYCLE @ style.T)
            rows.append(
                dict(
                    matchup=round(float(spread.std()), 2),
                    battles=battles,
                    last_champion=dict(zip(METHODS, x[:, :, 0].mean(0).round(1), strict=True)),
                    playoff=dict(zip(METHODS, x[:, :, 1].mean(0).round(1), strict=True)),
                    playoff_error=round(
                        float((x[:, :, 1].std(0, ddof=1) / args.runs**0.5).mean()), 1
                    ),
                    run_spread=round(float(x[:, :, 1].std(0, ddof=1).mean()), 1),
                )
            )
            print(json.dumps(rows[-1]), flush=True)
    args.out.write_text(
        json.dumps(dict(runs=args.runs, p48=matchups(), rows=rows), indent=1) + "\n"
    )


if __name__ == "__main__":
    main()

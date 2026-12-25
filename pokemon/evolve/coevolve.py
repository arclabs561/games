"""P126: players and teams that evolve against each other.

python -m pokemon.evolve.coevolve OUT START.json UNTIL [WORKERS]

Players are programs. In a player contest, two programs swap two teams on the same luck, so team strength cancels.
Teams are trios. In a team contest, one program plays both sides, so its strength cancels.
Every contest is kept in OUT/contests.jsonl and every player's origin in OUT/players.jsonl.
Programs that a language model writes enter through OUT/inbox at the next generation.
"""

import json
import os
import pickle
import re
import sys
from functools import cache
from pathlib import Path

import numpy as np

from pokemon.evolve import battles, tune
from pokemon.p110 import Pool
from pokemon.search_design import SIZE, breed, by_members, chance, fit, knockout

ALIVE, SLOTS, KEEP = 24, 60, 5
# A program must win this much more, in win rate, for every 1,000 words and signs of code.
# P126 bought about 2 points with its last 4,200, so new code has to pay at least that well.
PRICE = 0.005
# A newly written program gets this many tuned children, over two generations, before it can be dropped.
NURSE = 8
ANCHORS = ("plan", "estimate", "gen3")  # Old players that cannot breed but still have to be beaten.


@cache
def size(source: str) -> int:
    """Words and signs of code. Comments are free, and a long name counts once."""
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    return len(re.findall(r"\d*\.?\d+|\w+|[^\w\s]", code))


@cache
def species(source: str) -> str:
    """Two programs that differ only in their genes can mate gene by gene."""
    places, out, last = tune.genes(source), [], 0
    for a, b in places:
        out += [source[last:a], "#"]
        last = b
    return "".join(out) + source[last:]


def child(rng, mother: str, father: str) -> str:
    """Each gene from one parent or the other, then about a third of them moved a little."""
    a, b = tune.genes(mother), tune.genes(father)
    own = np.array([float(mother[i:j]) for i, j in a])
    other = np.array([float(father[i:j]) for i, j in b])
    value = np.where(rng.random(len(own)) < 0.5, own, other)
    value = value * np.exp(rng.normal(0, 0.2, len(own)) * (rng.random(len(own)) < 1 / 3))
    return tune.build(mother, a, np.log(np.maximum(value, 1e-6) / np.maximum(own, 1e-6)))


# How far, in log odds, a player's strength is expected to be from where it started.
APART = dict(anchor=1.0, start=0.5, model=0.4, genes=0.15)


def prior(players: list[dict]) -> np.ndarray:
    """A child is expected to be about as strong as its parents, give or take."""
    n = len(players)
    d = np.eye(n)
    for i, p in enumerate(players):
        for q in p["parents"]:
            d[i, q] -= 1 / len(p["parents"])
        d[i] /= APART[p["how"]]
    return d.T @ d


def ratings(pairs, scores, before: np.ndarray, steps: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Bradley-Terry strength in log odds, with its covariance."""
    n = len(before)
    w, h = np.zeros(n), before
    # Contests between the same two players add up, so long runs stay cheap.
    won, count = np.zeros((n, n)), np.zeros((n, n))
    np.add.at(won, (pairs[:, 0], pairs[:, 1]), scores)
    np.add.at(count, (pairs[:, 0], pairs[:, 1]), 1)
    for _ in range(steps):
        p = chance(w[:, None] - w[None])
        miss, info = won - count * p, count * p * (1 - p)
        info = info + info.T
        h = before + np.diag(info.sum(1)) - info
        w = w + np.linalg.solve(h, miss.sum(1) - miss.sum(0) - before @ w)
    return w, np.linalg.inv(h)


def table(pairs, scores, w: np.ndarray, weight: float = 20) -> np.ndarray:
    """Win rate of each player over each other one. Few contests lean on the ratings `w`."""
    n = len(w)
    won, count = np.zeros((n, n)), np.zeros((n, n))
    np.add.at(won, (pairs[:, 0], pairs[:, 1]), scores)
    np.add.at(won, (pairs[:, 1], pairs[:, 0]), 1 - scores)
    np.add.at(count, (pairs[:, 0], pairs[:, 1]), 1)
    np.add.at(count, (pairs[:, 1], pairs[:, 0]), 1)
    return (won + weight * chance(w[:, None] - w[None])) / (count + weight)


def judge(rng, players: list[dict], pairs, scores, draws: int = 24) -> tuple:
    """Each player's win rate against the strongest mix, and that mix.

    The mix is averaged over ratings that fit the results about equally well. Otherwise
    one lucky newcomer would become everybody's only opponent.
    """
    w, cov = ratings(pairs, scores, prior(players))
    # A child that has not played yet has only its parents' record, so it counts for nothing.
    played = np.zeros(len(players), bool)
    played[pairs] = True
    out = [i for i, p in enumerate(players) if p.get("broken") or not played[i]]
    weights = []
    for v in rng.multivariate_normal(w, cov, draws, method="cholesky"):
        rates = table(pairs, scores, v)
        rates[out], rates[:, out] = 0, 1
        weights.append(mix(rates, 600))
    p = np.mean(weights, 0)
    p[out] = 0
    p /= p.sum()
    values = table(pairs, scores, w) @ p
    values[out] = 0
    return values, p, np.sqrt(np.diag(cov))


def mix(rates: np.ndarray, steps: int = 4000) -> np.ndarray:
    """How often each player appears in the strongest mix: nobody gains by leaving it.

    A copy of a player shares that player's weight, so copies change no score.
    """
    pay, total = rates - 0.5, np.zeros(len(rates))
    log = np.zeros(len(rates))
    for _ in range(steps):
        p = np.exp(log - log.max())
        p /= p.sum()
        total += p
        log += 0.2 * pay @ p
    return total / total.sum()


class Teams:
    """One game's teams, evolved by knockouts that programs from the current mix play."""

    def __init__(self, game: str, rng):
        self.pool = Pool(game)
        self.n, self.log = len(self.pool.sets), []
        self.now = self.draw(rng, SIZE)

    def draw(self, rng, k):
        return np.array([rng.choice(self.n, 3, replace=False) for _ in range(k)])


class World:
    """Runs contests for both populations and writes each one down."""

    def __init__(self, out: Path):
        self.out = out
        self.workers: battles.Workers | None = None
        self.players: list[dict] = []
        self.contests: list[dict] = []

    def path(self, i: int) -> str:
        p = self.players[i]
        if p.get("old") in ANCHORS:
            return p["old"]
        return str(self.out / (p.get("old") or f"players/{i}.js"))

    def add(self, source: str, **facts) -> int:
        i = len(self.players)
        row = dict(id=i, **facts)
        if not facts.get("old"):
            (self.out / f"players/{i}.js").write_text(source)
        self.players.append(row)
        with (self.out / "players.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        return i

    def source(self, i: int) -> str:
        return (self.out / f"players/{i}.js").read_text()

    def battle(self, rows: list[tuple]) -> list[float | None]:
        """Rows of (program, program, rules, team, team, seed). A program that breaks a rule gives None."""
        groups: dict = {}
        for k, (a, b, rules, *_) in enumerate(rows):
            groups.setdefault((a, b, rules), []).append(k)
        parts = [ks[i : i + 40] for ks in groups.values() for i in range(0, len(ks), 40)]
        asked = [
            dict(
                job="match",
                rules=rows[ks[0]][2],
                turns=300,
                player=self.path(rows[ks[0]][0]),
                against=self.path(rows[ks[0]][1]),
                games=[dict(team=rows[k][3], rival=rows[k][4], seed=rows[k][5]) for k in ks],
            )
            for ks in parts
        ]
        out: list = [None] * len(rows)
        assert self.workers
        for ks, r in zip(parts, self.workers.ask(asked), strict=True):
            if "error" in r:
                # Blame one side, so that a broken newcomer cannot spoil its opponents' records.
                guilty = rows[ks[0]][1 if r.get("fault") == 1 else 0]
                self.players[guilty]["broken"] = r["error"]
                continue
            for k, x in zip(ks, r["ok"], strict=True):
                out[k] = x[0]
        return out

    def keep(self, rows: list[dict]) -> None:
        self.contests += rows
        with (self.out / "contests.jsonl").open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    def judged(self) -> tuple[np.ndarray, np.ndarray]:
        rows = [c for c in self.contests if c["kind"] == "players"]
        return np.array([[c["a"], c["b"]] for c in rows]), np.array([c["score"] for c in rows])


def player_contests(world: World, rng, teams: dict, alive: list, weights, generation: int) -> None:
    """All living players meet the same opponents with the same teams and luck."""
    slots, chosen = [], 0.8 * weights + 0.2 / len(weights)
    for game, t in teams.items():
        for k in range(SLOTS // len(teams)):
            # Half the teams are today's, half are random, so a player cannot learn only one field.
            pair = t.now[rng.choice(SIZE, 2, replace=False)] if k % 2 else t.draw(rng, 2)
            slots.append(
                (game, int(rng.choice(len(weights), p=chosen)), pair, rng.integers(0, 65536, 4))
            )
    rows, meta = [], []
    for game, rival, pair, seed in slots:
        pool = teams[game].pool
        x, y = (pool.team(p) for p in pair)
        rules = pool.spec["rules"]["simulator"]
        for a in alive:
            if a != rival:
                meta.append(dict(game=game, a=a, b=rival, teams=pair.tolist(), seed=seed.tolist()))
                rows += [
                    (a, rival, rules, x, y, seed.tolist()),
                    (a, rival, rules, y, x, seed.tolist()),
                ]
    won = world.battle(rows)
    world.keep(
        [
            dict(
                kind="players", generation=generation, score=(won[2 * k] + won[2 * k + 1]) / 2, **m
            )
            for k, m in enumerate(meta)
            if won[2 * k] is not None and won[2 * k + 1] is not None
        ]
    )


class Pilots:
    """The three calls `search_design` needs, with programs drawn from the mix playing both sides."""

    def __init__(self, world, teams, weights, generation):
        self.world, self.teams, self.weights = world, teams, weights
        self.n, self.generation = teams.n, generation

    def draw(self, rng, k):
        return self.teams.draw(rng, k)

    def play(self, rng, a, b):
        pool, pilots = self.teams.pool, rng.choice(len(self.weights), len(a), p=self.weights)
        rows = [
            (
                int(p),
                int(p),
                pool.spec["rules"]["simulator"],
                pool.team(x),
                pool.team(y),
                s.tolist(),
            )
            for p, x, y, s in zip(pilots, a, b, rng.integers(0, 65536, (len(a), 4)), strict=True)
        ]
        won = [0.5 if w is None else w for w in self.world.battle(rows)]
        self.world.keep(
            [
                dict(kind="teams", generation=self.generation, game=pool.game, pilot=r[0],
                     teams=[x.tolist(), y.tolist()], seed=r[5], score=w)
                for r, x, y, w in zip(rows, a, b, won, strict=True)
            ]
        )  # fmt: skip
        won = np.array(won)
        return np.where(won == 0.5, rng.random(len(won)) < 0.5, won > 0.5)


def evolve_teams(world: World, rng, t: Teams, weights, generation: int) -> None:
    pilots = Pilots(world, t, weights, generation)
    score = knockout(pilots, rng, t.now, t.log) + knockout(pilots, rng, t.now, t.log)
    t.now = breed(pilots, rng, t.now, score)
    t.now[-12:] = by_members(pilots, rng, t.log, 12)


def breed_players(world: World, rng, value: np.ndarray, generation: int) -> list:
    """Take the best players ever made, at most two of a kind, and add children of relatives.

    A good player that had one bad generation can therefore come back.
    """
    # Length has a price, so a longer program stays only if it wins measurably more.
    worth = {a: value[a] - PRICE * size(world.source(a)) / 1000 for a in made(world)}
    order = sorted(worth, key=lambda a: -worth[a])
    kind = {a: species(world.source(a)) for a in order}
    kept: list = []
    for a in order:
        if sum(kind[k] == kind[a] for k in kept) < 2 and len(kept) < KEEP:
            kept.append(a)
    seen = {world.source(a) for a in kept}
    # A new rule is judged with tuned numbers, not only with the first ones its writer guessed.
    fresh = [a for a in order if generation - world.players[a].get("written", -9) < 2]
    out = kept + [a for a in fresh if a not in kept]
    for a in fresh:
        for _ in range(NURSE // 2):
            source = child(rng, world.source(a), world.source(a))
            out.append(world.add(source, born=generation, parents=[a], how="genes"))
    tries = 0
    while len(out) < ALIVE and tries < 200:
        tries += 1
        mother = kept[min(int(rng.exponential(1.5)), len(kept) - 1)]
        family = [a for a in order if kind[a] == kind[mother]]
        father = family[int(rng.integers(min(4, len(family))))]
        source = child(rng, world.source(mother), world.source(father))
        if source in seen:
            continue
        seen.add(source)
        out.append(world.add(source, born=generation, parents=[mother, father], how="genes"))
    return out


def made(world: World) -> list:
    """Every working program of this run that has played, alive or not."""
    played = {i for c in world.contests if c["kind"] == "players" for i in (c["a"], c["b"])}
    return [
        i
        for i, p in enumerate(world.players)
        if i in played and not p.get("old") and not p.get("broken")
    ]


def adopt(world: World, generation: int) -> list:
    """Programs written since the last generation, each with a note naming its parents and idea."""
    out = []
    for note in sorted((world.out / "inbox").glob("*.json")):
        facts = json.loads(note.read_text())
        source = note.with_suffix(".js").read_text()
        out.append(
            world.add(source, born=generation, written=generation, how="model",
                      parents=facts["parents"], idea=facts["idea"])
        )  # fmt: skip
        for f in (note, note.with_suffix(".js")):
            f.rename(world.out / "adopted" / f"{out[-1]}{f.suffix}")
    return out


def begin(out: Path, start: Path, label: int) -> dict:
    for name in ("players", "inbox", "adopted"):
        (out / name).mkdir(parents=True)
    world, rng = World(out), np.random.default_rng(label)
    first = json.loads(start.read_text())
    for name in ANCHORS:
        world.add("", old=name, how="anchor", parents=[])
    # The best player of an earlier study may join as one more opponent to beat.
    if "anchor" in first:
        (out / "anchor.js").write_bytes(Path(first["anchor"]).read_bytes())
        world.add("", old="anchor.js", how="anchor", parents=[])
    alive = [
        world.add(Path(p).read_text(), how="start", parents=[], born=0, name=n)
        for n, p in first.items()
        if n != "anchor"
    ]
    teams = {g: Teams(g, rng) for g in battles.GAMES}
    weights = np.full(len(world.players), 1 / len(world.players))
    return dict(world=world, rng=rng, alive=alive, teams=teams, weights=weights, generation=0)


def run(out: Path, start: Path, until: int, count: int, label: int = 126) -> None:
    """Continue a run to generation `until`. The whole state is saved after each one."""
    saved = out / "state.pkl"
    s = pickle.loads(saved.read_bytes()) if saved.exists() else begin(out, start, label)
    world, rng, teams = s["world"], s["rng"], s["teams"]
    # A copied folder continues as its own run.
    world.out = out
    world.workers = battles.Workers(out, count)
    for generation in range(s["generation"], until):
        alive = s["alive"] + adopt(world, generation)
        weights = np.append(s["weights"], np.zeros(len(world.players) - len(s["weights"])))
        player_contests(world, rng, teams, alive, weights, generation)
        value, weights, error = judge(rng, world.players, *world.judged())
        for t in teams.values():
            evolve_teams(world, rng, t, weights, generation)
        best = max(made(world), key=lambda a: value[a] - PRICE * size(world.source(a)) / 1000)
        row = dict(
            generation=generation,
            best=best,
            size=size(world.source(best)),
            alive=alive,
            value={a: round(float(value[a]), 4) for a in alive},
            error={a: round(float(error[a]), 3) for a in alive},
            mix={i: round(float(w), 4) for i, w in enumerate(weights) if w > 0.01},
            broken=[i for i, p in enumerate(world.players) if p.get("broken")],
            teams={g: t.now.tolist() for g, t in teams.items()},
        )
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(generation, "best", best, f"{value[best]:.3f}", "mix", row["mix"], flush=True)
        s |= dict(weights=weights, generation=generation + 1)
        s["alive"] = breed_players(world, rng, value, generation)
        world.workers = None
        (out / "state.tmp").write_bytes(pickle.dumps(s))
        (out / "state.tmp").replace(saved)
        world.workers = battles.Workers(out, count)
    for g, t in teams.items():
        w, _ = fit(t.n, t.log)
        tried = np.unique(
            np.sort(np.concatenate([x for a, b, _ in t.log for x in (a, b)]), 1), axis=0
        )
        top = tried[np.argsort(-w[tried].sum(1))[:20]]
        print(g, [[t.pool.names[i] for i in x] for x in top[:3]])
        (out / f"teams-{g}.json").write_text(json.dumps(top.tolist()) + "\n")


if __name__ == "__main__":
    os.nice(19)
    # The saved state must name this module, not `__main__`, so that other programs can open it.
    from pokemon.evolve.coevolve import run

    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int((sys.argv[4:] or [3])[0]))

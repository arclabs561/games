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
import subprocess
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from pokemon.evolve import battles, tune
from pokemon.p110 import Pool
from pokemon.search_design import SIZE, by_members, chance, fit, knockout
from pokemon.tournament_run import Worker

ALIVE, KEEP, LEAGUE = 24, 5, 8
WAIT = 180  # Seconds for 40 battles, which normally take under 10.
# Players and paired contests in each round of a generation. Most children are clearly no better
# than their parents, so those that look worst stop early and the rest get their battles.
ROUNDS = ((24, 40), (12, 80), (6, 160))
# A program must win this much more, in win rate, for every 1,000 words and signs of code.
# P126 bought about 2 points with its last 4,200, so new code has to pay at least that well.
PRICE = 0.005
# In P127's trials, children that chose differently from their parent more often than this lost
# 12 points on average, against 1 for the others.
BOLD = 0.2
# A newly written program gets this many tuned children, over two generations, before it can be dropped.
NURSE = 8
ANCHORS = ("plan", "estimate", "gen3")  # Old players that cannot breed but still have to be beaten.


@cache
def size(source: str) -> int:
    """Words and signs of code. Comments are free, and a long name counts once."""
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    return len(re.findall(r"\d*\.?\d+|\w+|[^\w\s]", code))


@cache
def pieces(source: str) -> Counter:
    """The words and signs of a program with their counts, to see which parent a child is closer to."""
    return Counter(re.findall(r"\d*\.?\d+|\w+|[^\w\s]", source))


@cache
def species(source: str) -> str:
    """Two programs that differ only in their genes can mate gene by gene."""
    places, out, last = tune.genes(source), [], 0
    for a, b in places:
        out += [source[last:a], "#"]
        last = b
    return "".join(out) + source[last:]


def child(rng, mother: str, father: str) -> str:
    """Each gene from one parent or the other, then about a third of them moved.

    P127's trial moved them by 20%, and its children were as strong as their parents to within
    what 280 contests can show. Larger steps give selection something to see.
    """
    a, b = tune.genes(mother), tune.genes(father)
    own = np.array([float(mother[i:j]) for i, j in a])
    other = np.array([float(father[i:j]) for i, j in b])
    value = np.where(rng.random(len(own)) < 0.5, own, other)
    value = value * np.exp(rng.normal(0, 0.5, len(own)) * (rng.random(len(own)) < 1 / 3))
    return tune.build(mother, a, np.log(np.maximum(value, 1e-6) / np.maximum(own, 1e-6)))


def trees(asks: list[dict]) -> list[dict]:
    """Mix two programs, or change one, rule by rule. See tree.js."""
    if not asks:
        return []
    done = subprocess.run(
        ["node", str(battles.HERE / "tree.js"), str(battles.DEPS / "showdown/node_modules")],
        input="\n".join(map(json.dumps, asks)), capture_output=True, text=True, check=True,
    )  # fmt: skip
    return [json.loads(x) for x in done.stdout.splitlines()]


# How far, in log odds, a player's strength is expected to be from where it started.
# "genes" moved numbers only, "mix" took rules from two parents, "tree" had a rule changed.
BRED = dict(genes=0.15, mix=0.25, tree=0.4)
APART = dict(anchor=1.0, start=0.5, model=0.4) | BRED
# A changed rule usually hurts: 1.8 points on average in P127's first trial. Expecting no loss
# made ratings climb a little with every generation.
LEAN = dict(tree=-0.07)


def prior(players: list[dict]) -> np.ndarray:
    """A child is expected to be about as strong as its parents, give or take."""
    n = len(players)
    d = np.eye(n)
    for i, p in enumerate(players):
        for q in p["parents"]:
            d[i, q] -= 1 / len(p["parents"])
        d[i] /= APART[p["how"]]
    return d.T @ d


def expected(players: list[dict]) -> np.ndarray:
    """Each player's strength before any contest: its parents' average, less what such a change costs."""
    out = np.zeros(len(players))
    for i, p in enumerate(players):  # Parents always come before their children.
        out[i] = LEAN.get(p["how"], 0) + (out[p["parents"]].mean() if p["parents"] else 0)
    return out


def ratings(
    pairs, scores, before: np.ndarray, center: np.ndarray | float = 0.0, steps: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    """Bradley-Terry strength in log odds, with its covariance."""
    n = len(before)
    w, h = np.zeros(n) + center, before
    # Contests between the same two players add up, so long runs stay cheap.
    won, count = np.zeros((n, n)), np.zeros((n, n))
    np.add.at(won, (pairs[:, 0], pairs[:, 1]), scores)
    np.add.at(count, (pairs[:, 0], pairs[:, 1]), 1)
    for _ in range(steps):
        p = chance(w[:, None] - w[None])
        miss, info = won - count * p, count * p * (1 - p)
        info = info + info.T
        h = before + np.diag(info.sum(1)) - info
        w = w + np.linalg.solve(h, miss.sum(1) - miss.sum(0) - before @ (w - center))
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


def league(world: "World", strength: np.ndarray) -> list[int]:
    """The few players that everybody is measured against: the best, two of a line at most, and the old ones."""
    out: list = []
    for i in sorted(made(world), key=lambda i: -strength[i]):
        if sum(line(world, k) == line(world, i) for k in out) < 2 and len(out) < LEAGUE:
            out.append(i)
    return out + [i for i, p in enumerate(world.players) if p.get("old")]


def judge(rng, world: "World", draws: int = 24) -> tuple:
    """Each player's win rate against the league's strongest mix, that mix, and the rating errors.

    Opponents come from the league, so its members meet each other often enough to show who beats
    whom. The mix is averaged over ratings that fit the results about equally well. Otherwise one
    lucky newcomer would become everybody's only opponent.
    """
    pairs, scores = world.judged()
    n = len(world.players)
    w, cov = ratings(pairs, scores, prior(world.players), expected(world.players))
    members = league(world, w)
    own = np.ix_(members, members)
    weights = [
        mix(table(pairs, scores, v)[own])
        for v in rng.multivariate_normal(w, cov, draws, method="cholesky")
    ]
    p = np.zeros(n)
    p[members] = np.mean(weights, 0)
    values = table(pairs, scores, w) @ p
    played = np.isin(np.arange(n), pairs)
    values[[i for i in range(n) if world.players[i].get("broken") or not played[i]]] = 0
    return values, p, np.sqrt(np.diag(cov))


def mix(rates: np.ndarray, steps: int = 20000) -> np.ndarray:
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
        self.log = []
        self.now = self.draw(rng, SIZE)

    @property
    def n(self):
        return len(self.pool.sets)

    def draw(self, rng, k):
        """Random teams. They only use the pool's first set of each species, so that they stay
        the same yardstick when new sets join."""
        first = len(set(self.pool.names))
        return np.array([rng.choice(first, 3, replace=False) for _ in range(k)])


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
        lost: Counter = Counter()
        for ks, q, r in zip(parts, asked, self.workers.ask(asked, WAIT), strict=True):
            if "error" in r:
                lost[r["error"]] += len(ks)
                # Blame one side, so that a broken newcomer cannot spoil its opponents' records.
                for i in self.guilty(rows[ks[0]][:2], q, r):
                    self.players[i]["broken"] = r["error"]
                continue
            for k, x in zip(ks, r["ok"], strict=True):
                out[k] = x[0]
        for error, count in lost.items():
            print(f"{count} battles lost: {error}", flush=True)
        return out

    def guilty(self, couple: tuple, request: dict, reply: dict) -> list[int]:
        """Who broke a rule. When a worker just stopped, each program replays the battles against a trusted player."""
        if reply.get("fault") is not None:
            return [couple[reply["fault"]]]
        assert self.workers
        alone = [
            request | dict(player=i, against="plan") for i in ("plan", *map(self.path, couple))
        ]
        control, *replies = self.workers.ask(alone, WAIT)
        # When even the trusted player cannot finish in time, the computer is at fault.
        if "error" in control:
            return []
        return [
            i for i, r in zip(couple, replies, strict=True) if "error" in r and r.get("fault") != 1
        ]

    def trim(self, generation: int) -> None:
        """Forget what an interrupted generation wrote after the last saved state."""
        log = self.out / "log.jsonl"
        old = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        old = {r["generation"]: r for r in old if r["generation"] < generation}
        kept = dict(players=self.players, contests=self.contests, log=old.values())
        for name, rows in kept.items():
            (self.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def keep(self, rows: list[dict]) -> None:
        self.contests += rows
        with (self.out / "contests.jsonl").open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    def judged(self) -> tuple[np.ndarray, np.ndarray]:
        rows = [c for c in self.contests if c["kind"] == "players"]
        return np.array([[c["a"], c["b"]] for c in rows]), np.array([c["score"] for c in rows])


def player_contests(
    world: World, rng, teams: dict, alive: list, weights, generation: int, count: int
) -> None:
    """All living players meet the same opponents with the same teams and luck."""

    # A quarter from the strongest mix and a quarter from its members alike. The mix alone can be
    # nearly one program, and then players only learn to beat that one.
    # The other half are the players that every generation meets. Without them, each generation is
    # compared only with the last one. P127's first trial then rated its leaders 7 points too high.
    def sound(places):
        return [int(i) for i in places if not world.players[i].get("broken")]

    slots, inside = [], sound(np.flatnonzero(weights))
    fixed = sound(i for i, p in enumerate(world.players) if p["how"] in ("anchor", "start"))
    chosen = np.zeros(len(weights))
    chosen[inside] += 0.25 * weights[inside] + 0.25 / len(inside)
    chosen[fixed] += 0.5 / max(len(fixed), 1)
    chosen /= chosen.sum()
    for game, t in teams.items():
        for k in range(count // len(teams)):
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
        self.n, self.generation, self.kin = teams.n, generation, teams.pool.kin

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


def rebuild(world: World, rng, t: Teams, generation: int, share: float) -> None:
    """Give one member of about `share` of the teams a new move, item or spread.

    The first two teams stay as they are. Every new set is written down, since contests name sets
    only by their place in the pool.
    """
    judge = Worker(battles.DEPS)
    try:
        for team in t.now[2:]:
            if rng.random() < share:
                k, before = rng.integers(3), t.n
                old = int(team[k])
                team[k] = t.pool.vary(rng, old, judge)
                if t.n > before:
                    row = dict(game=t.pool.game, id=before, parent=old, generation=generation,
                               set=t.pool.sets[before])  # fmt: skip
                    with (world.out / "builds.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
    finally:
        judge.close()


def evolve_teams(world: World, rng, t: Teams, weights, generation: int, builds: float = 0) -> None:
    """Play two knockouts, then draw the next teams from the ratings of single members.

    Mating the winners as well was not shown to give better teams (P130). With `builds`,
    one member of about that share of the new teams then gets a new move, item or spread.
    """
    pilots = Pilots(world, t, weights, generation)
    for _ in range(2):
        knockout(pilots, rng, t.now, t.log)
    t.now = np.array(by_members(pilots, rng, t.log, SIZE))
    if builds:
        rebuild(world, rng, t, generation, builds)


def line(world: World, i: int) -> int:
    """The written program that a player descends from, through the parent it is closest to."""
    while world.players[i]["how"] in BRED:
        i = world.players[i]["parents"][0]
    return i


def apart(one: str, other: str) -> int:
    """How many words and signs differ between two programs, wherever they stand."""
    a, b = pieces(one), pieces(other)
    return ((a - b) + (b - a)).total()


def litter(world: World, rng, kept: list, order: list, count: int) -> list[dict]:
    """Children that each take after two parents, then differ from both in one way.

    Mixing goes rule by rule and number by number. Then three in four get one change to a rule:
    swapped branches, a dropped condition, a rule from elsewhere. The others move some numbers.
    `did` lists both steps, and the parent that a child is closest to comes first.
    """
    pairs = []
    for _ in range(count):
        mother = kept[min(int(rng.exponential(1.5)), len(kept) - 1)]
        # Half mate within the family, where parts fit. Half mate with any other good player.
        family = [a for a in order if line(world, a) == line(world, mother)][:4]
        near = [a for a in (family if rng.random() < 0.5 else kept) if a != mother]
        pairs.append((mother, near[int(rng.integers(len(near)))] if near else mother))
    seeds = rng.integers(0, 2**31, (count, 2)).tolist()
    text = {a: world.source(a) for pair in pairs for a in pair}
    mixed = trees(
        [dict(how="mix", mother=text[m], father=text[f], seed=s[0])
         for (m, f), s in zip(pairs, seeds, strict=True)]
    )  # fmt: skip
    out = []
    for x, (m, f) in zip(mixed, pairs, strict=True):
        source = x.get("child", text[m])
        # Some pairs do not fit together. Their child is then the mother's alone.
        both = [] if source == text[m] else sorted((m, f), key=lambda p: apart(source, text[p]))
        out.append(dict(source=source, parents=both or [m], did=x.get("did", []) if both else []))
    change = [k for k in range(count) if rng.random() < 0.75]
    asks = [
        dict(how="change", mother=out[k]["source"], father=text[pairs[k][1]], seed=seeds[k][1])
        for k in change
    ]
    changed = dict(zip(change, trees(asks), strict=True))
    for k, x in enumerate(out):
        if "child" in changed.get(k, {}):
            x |= dict(source=changed[k]["child"], did=x["did"] + changed[k]["did"], how="tree")
        else:
            crossed = species(x["source"]) != species(text[x["parents"][0]])
            x |= dict(
                source=child(rng, x["source"], x["source"]), how="mix" if crossed else "genes"
            )
    return out


def meet(world: World, rng, teams: dict, player: int, count: int = 6) -> Path:
    """Positions that a good player gets into, to compare children without battles."""
    assert world.workers
    asked = [
        dict(job="states", rules=t.pool.spec["rules"]["simulator"], turns=300,
             player=world.path(player), against="plan",
             games=[dict(team=t.pool.team(x), rival=t.pool.team(y),
                         seed=rng.integers(0, 65536, 4).tolist())
                    for x, y in zip(t.draw(rng, count), t.draw(rng, count), strict=True)])
        for t in teams.values()
    ]  # fmt: skip
    replies = world.workers.ask(asked)
    for r in replies:
        if "error" in r:
            raise RuntimeError(
                f"Player {player} failed while positions were recorded: {r['error']}"
            )
    file = world.out / "states.json"
    file.write_text(json.dumps([b for r in replies for b in r["ok"]]))
    return file


def novel(world: World, states: Path, mothers: list, children: list[dict]) -> list[dict]:
    """Children that run, act unlike every parent and earlier sibling, but mostly like their own."""
    assert world.workers
    trial = world.out / "trial"
    trial.mkdir(exist_ok=True)
    files = [Path(world.path(m)) for m in mothers]
    for k, x in enumerate(children):
        files.append(trial / f"{k}.js")
        files[-1].write_text(x["source"])
    parts = [files[i : i + 8] for i in range(0, len(files), 8)]
    asked = [dict(job="choices", states=str(states), players=list(map(str, p))) for p in parts]
    picks = []
    for part, r in zip(parts, world.workers.ask(asked), strict=True):
        picks += r.get("ok", ["stopped"] * len(part))
    acts = dict(zip(mothers, picks, strict=False))
    seen = {str(p) for p in acts.values()}
    out = []
    for x, p in zip(children, picks[len(mothers) :], strict=True):
        own = acts[x["parents"][0]]
        if not isinstance(p, list) or not isinstance(own, list) or str(p) in seen:
            continue
        if np.mean([a != b for a, b in zip(p, own, strict=True)]) <= BOLD:
            seen.add(str(p))
            out.append(x)
    return out


def worth(world: World, value, a: int) -> float:
    """Length has a price, so a longer program stays only if it wins measurably more."""
    return value[a] - PRICE * size(world.source(a)) / 1000


def breed_players(world: World, rng, value: np.ndarray, generation: int, teams: dict) -> list:
    """Take the best players ever made, at most two of a line, and add their children.

    A good player that had one bad generation can therefore come back.
    """
    order = sorted(made(world), key=lambda a: -worth(world, value, a))
    kept: list = []
    for a in order:
        if sum(line(world, k) == line(world, a) for k in kept) < 2 and len(kept) < KEEP:
            kept.append(a)
    # A new rule is judged with tuned numbers, not only with the first ones its writer guessed.
    fresh = [a for a in order if generation - world.players[a].get("written", -9) < 2]
    out = kept + [a for a in fresh if a not in kept]
    for a in fresh:
        for _ in range(NURSE // 2):
            source = child(rng, world.source(a), world.source(a))
            out.append(world.add(source, born=generation, parents=[a], how="genes"))
    need = ALIVE - len(out)
    if need > 0:
        # Trying three times as many costs seconds, because no battles are needed to drop
        # children that crash or change nothing.
        states = meet(world, rng, teams, kept[0])
        children = litter(world, rng, kept, order, 3 * need)
        parents = sorted({*kept, *(p for x in children for p in x["parents"])})
        for x in novel(world, states, parents, children)[:need]:
            out.append(world.add(x.pop("source"), born=generation, **x))
    return out


def made(world: World) -> list:
    """Every working program of this run that has played, alive or not."""
    played = {i for c in world.contests if c["kind"] == "players" for i in (c["a"], c["b"])}
    return [
        i
        for i, p in enumerate(world.players)
        if i in played and not p.get("old") and not p.get("broken")
    ]


def adopt(world: World, generation: int) -> list[tuple[int, str]]:
    """Programs written since the last generation, each with a note naming its parents and idea."""
    out = []
    for note in sorted((world.out / "inbox").glob("*.json")):
        facts = json.loads(note.read_text())
        source = note.with_suffix(".js").read_text()
        i = world.add(source, born=generation, written=generation, how="model",
                      parents=facts["parents"], idea=facts["idea"])  # fmt: skip
        out.append((i, note.stem))
    return out


def file_away(out: Path, taken: list[tuple[int, str]]) -> None:
    """Move adopted programs out of the inbox, once the state that holds them is saved."""
    for i, name in taken:
        for end in (".json", ".js"):
            if (out / "inbox" / (name + end)).exists():
                (out / "inbox" / (name + end)).rename(out / "adopted" / f"{i}{end}")


def begin(out: Path, start: Path, label: int) -> dict:
    for name in ("players", "inbox", "adopted"):
        (out / name).mkdir(parents=True, exist_ok=True)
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
    world.trim(s["generation"])
    if saved.exists():
        file_away(out, s.get("taken", []))
    for generation in range(s["generation"], until):
        taken = adopt(world, generation)
        alive = s["alive"] + [i for i, _ in taken]
        weights = np.append(s["weights"], np.zeros(len(world.players) - len(s["weights"])))
        field, rounds = alive, []
        for places, contests in ROUNDS:
            if rounds:
                field = sorted(
                    (a for a in field if not world.players[a].get("broken")),
                    key=lambda a: -worth(world, value, a),
                )[:places]
            rounds.append(field)
            player_contests(world, rng, teams, field, weights, generation, contests)
            value, weights, error = judge(rng, world)
        for t in teams.values():
            evolve_teams(world, rng, t, weights, generation)
        best = max(made(world), key=lambda a: worth(world, value, a))
        row = dict(
            generation=generation,
            best=best,
            size=size(world.source(best)),
            alive=alive,
            rounds=rounds[1:],
            value={a: round(float(value[a]), 4) for a in alive},
            error={a: round(float(error[a]), 3) for a in alive},
            mix={i: round(float(w), 4) for i, w in enumerate(weights) if w > 0.01},
            broken=[i for i, p in enumerate(world.players) if p.get("broken")],
            teams={g: t.now.tolist() for g, t in teams.items()},
        )
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(generation, "best", best, f"{value[best]:.3f}", "mix", row["mix"], flush=True)
        s |= dict(weights=weights, generation=generation + 1, taken=taken)
        s["alive"] = breed_players(world, rng, value, generation, teams)
        world.workers = None
        (out / "state.tmp").write_bytes(pickle.dumps(s))
        (out / "state.tmp").replace(saved)
        file_away(out, taken)
        world.workers = battles.Workers(out, count)
    for g, t in teams.items():
        w, _ = fit(t.n, t.log, kin=t.pool.kin)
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

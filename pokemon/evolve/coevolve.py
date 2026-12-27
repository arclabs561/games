"""What the parts of a run share: its players, its teams, and how one generation of teams gives the next.

`bank.py` is the loop. In a team contest one program plays both sides, so its strength cancels.
"""

import json
import re
import subprocess
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from pokemon.evolve import battles
from pokemon.p110 import Pool
from pokemon.search_design import SIZE, by_members, knockout

WAIT = 180  # Seconds for 40 battles, which normally take under 10.
# A program must win this much more, in win rate, for every 1,000 words and signs of code.
# P126 bought about 2 points with its last 4,200, so new code has to pay at least that well.
PRICE = 0.005
ANCHORS = ("plan", "estimate", "gen3")  # Old players that cannot breed but still have to be beaten.


@cache
def size(source: str) -> int:
    """Words and signs of code. Comments are free, and a long name counts once."""
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    return len(re.findall(r"\d*\.?\d+|\w+|[^\w\s]", code))


def trees(asks: list[dict]) -> list[dict]:
    """Mix two programs, or change one, rule by rule. See tree.js."""
    if not asks:
        return []
    done = subprocess.run(
        ["node", str(battles.HERE / "tree.js"), str(battles.DEPS / "showdown/node_modules")],
        input="\n".join(map(json.dumps, asks)), capture_output=True, text=True, check=True,
    )  # fmt: skip
    return [json.loads(x) for x in done.stdout.splitlines()]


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
    """The players of a run, and the workers that play their battles."""

    def __init__(self, out: Path):
        self.out = out
        self.workers: battles.Workers | None = None
        self.players: list[dict] = []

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


class Pilots:
    """The three calls `search_design` needs, with programs drawn from the mix playing both sides."""

    def __init__(self, world, teams, weights):
        self.world, self.teams, self.weights = world, teams, weights
        self.n, self.kin = teams.n, teams.pool.kin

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
        won = np.array(won)
        return np.where(won == 0.5, rng.random(len(won)) < 0.5, won > 0.5)


def evolve_teams(world: World, rng, t: Teams, weights) -> None:
    """Play two knockouts, then draw the next teams from the ratings of single members.

    Mating the winners as well was not shown to give better teams (P130).
    """
    pilots = Pilots(world, t, weights)
    for _ in range(2):
        knockout(pilots, rng, t.now, t.log)
    t.now = np.array(by_members(pilots, rng, t.log, SIZE))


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

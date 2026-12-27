"""Every Pokémon and every legal set of a game, as the genes of teams.

A member is a species with four moves, an item, an ability, a nature, training (EVs), inborn values (IVs) and a gender. Each is drawn at random from all that the game
has, and the simulator's validator says whether the whole is legal. Nothing here says what is good. The species that a tournament bans stay out.
"""

import json
import subprocess
from functools import cache

import numpy as np

from pokemon import tournament
from pokemon.evolve import battles
from pokemon.tournament_run import Worker

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
PARTS = ("move", "item", "ability", "nature", "evs", "ivs")


@cache
def facts(rules: str) -> dict:
    node = ["node", str(battles.HERE / "universe.js"), str(battles.DEPS / "showdown/dist/sim"), rules]  # fmt: skip
    return json.loads(subprocess.run(node, capture_output=True, text=True, check=True).stdout)


class Universe:
    def __init__(self, game: str, size: int | None = None):
        """With `size`, a team has so many Pokémon instead of what the game's tournament asks for."""
        self.game, self.spec = game, tournament.load(f"{game}-climb")
        self.rules = self.spec["rules"]["simulator"]
        self.size = size or self.spec["teams"]["size"]
        x = facts(self.rules)
        # A ban holds for every form of the Pokémon.
        banned = {s["number"] for s in x["species"] if s["name"] in self.spec["teams"]["banned"]}
        self.gen, self.items, self.natures = x["gen"], x["items"], x["natures"]
        self.species = {s["name"]: s for s in x["species"] if s["number"] not in banned}
        self.referee = Worker(battles.DEPS)

    def number(self, member: dict) -> int:
        """All forms of a Pokémon have one number."""
        return self.species[member["species"]]["number"]

    def faults(self, member: dict) -> list:
        return self.referee.ask(job="legal", rules=self.rules, team=[member])

    def evs(self, rng) -> dict:
        if self.gen < 3:
            return dict.fromkeys(STATS, 255)
        # 127 steps of 4 points among six stats, at most 63 in one. A small number draws uneven splits, so few stats get most.
        share = rng.multinomial(127, rng.dirichlet(np.full(6, 0.4)))
        return {s: 4 * min(63, int(n)) for s, n in zip(STATS, share, strict=True)}

    def ivs(self, rng) -> dict:
        if self.gen > 2:
            return dict(zip(STATS, rng.integers(0, 32, 6).tolist(), strict=True))
        # Before Ruby a stat has 16 values, both special stats share one, and that of HP follows from the others.
        a, d, s, c = rng.integers(0, 16, 4).tolist()
        hp = 8 * (a % 2) + 4 * (d % 2) + 2 * (s % 2) + c % 2
        return dict(zip(STATS, (2 * hp, 2 * a, 2 * d, 2 * c, 2 * c, 2 * s), strict=True))

    def member(self, rng) -> dict:
        """A random legal member. Every species is equally likely."""
        name = str(rng.choice([*self.species]))
        s = self.species[name]
        while True:
            moves = rng.choice(s["moves"], min(4, len(s["moves"])), replace=False).tolist()
            m = dict(name="", species=name, moves=moves, item=s["item"] or str(rng.choice(self.items)), ability=str(rng.choice(s["abilities"])), nature=str(rng.choice(self.natures)),
                     evs=self.evs(rng), ivs=self.ivs(rng), gender=str(rng.choice(s["genders"])) if self.gen > 2 else "", level=self.spec["rules"]["level"], shiny=False)  # fmt: skip
            if not self.faults(m):
                return m
            # Some species have no legal set at this level at all, so draw another one now and then.
            if rng.random() < 0.1:
                return self.member(rng)

    def vary(self, rng, member: dict) -> tuple[dict, str]:
        """The member with one part drawn anew, and which part."""
        s = self.species[member["species"]]
        for _ in range(30):
            part, new = str(rng.choice(PARTS)), dict(member)
            if part == "move":
                left = [x for x in s["moves"] if x not in member["moves"]]
                if not left:
                    continue
                new["moves"] = [*member["moves"]]
                new["moves"][rng.integers(len(new["moves"]))] = str(rng.choice(left))
            elif part in ("evs", "ivs"):
                new[part] = getattr(self, part)(rng)
            else:
                new[part] = str(rng.choice({"item": self.items, "ability": s["abilities"], "nature": self.natures}[part]))  # fmt: skip
            if new != member and not self.faults(new):
                return new, part
        return member, ""

    def blend(self, rng, a: dict, b: dict) -> dict:
        """A child of two members of one species: each part from either, if the whole is legal."""
        for _ in range(10):
            new = {k: (a, b)[rng.integers(2)][k] for k in a}
            new["moves"] = rng.choice(sorted({*a["moves"], *b["moves"]}), len(a["moves"]), replace=False).tolist()  # fmt: skip
            if not self.faults(new):
                return new
        return a

    def team(self, rng) -> list[dict]:
        out: list = []
        while len(out) < self.size:
            m = self.member(rng)
            if self.number(m) not in [self.number(x) for x in out]:
                out.append(m)
        return out

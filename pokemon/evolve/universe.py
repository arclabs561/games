"""Every Pokémon and every legal set of a game, as the genes of teams.

A member is a species with four moves, an item, an ability, a nature, training (EVs), inborn values (IVs) and a gender. Each is drawn at random from all that the game
has, and the simulator's validator says whether the whole is legal. Nothing here says what is good, unless
a run is given statistics of what people use (`learn`). The species that a tournament bans stay out.

Under the rules of a format such as gen3ou, inborn values cost nothing, and people have them all. There they are no gene but follow from the moves: all 31, or the best that give
Hidden Power its type. One random step in one stat is worth too little for the battles of a run to see, so as genes they stayed poor and used up a fifth of the changes.
"""

import json
import subprocess
import weakref
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from pokemon import tournament
from pokemon.evolve import battles
from pokemon.tournament_run import Worker

# The order in which the lowest bits of the inborn values make up the type of Hidden Power, and the types they stand for.
BITS = ("hp", "atk", "def", "spe", "spa", "spd")
KINDS = "Fighting Flying Poison Ground Rock Bug Ghost Steel Fire Water Grass Electric Psychic Ice Dragon Dark".split()  # fmt: skip
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
PARTS = ("move", "item", "ability", "nature", "evs", "ivs")
# Each gene changes as often as the next, and four of the nine are moves. When each kind of part came as often, some good moves came up in 2 of 2500 members.
OFTEN = np.array([4, 1, 1, 1, 1, 1]) / 9
# The share of changes that take over the part of another Pokémon. Otherwise a good item or nature could only spread together with its species.
BORROW = 0.5


def plain(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


@cache
def facts(rules: str) -> dict:
    node = ["node", str(battles.HERE / "universe.js"), str(battles.DEPS / "showdown/dist/sim"), rules]  # fmt: skip
    return json.loads(subprocess.run(node, capture_output=True, text=True, check=True).stdout)


class Universe:
    def __init__(self, game: str, size: int | None = None, rules: str | None = None):
        """With `size`, a team has so many Pokémon instead of what the game's tournament asks for. With `rules`, a format of Showdown such as gen3ou, its bans and
        clauses hold in place of the tournament's, at level 100. Teams that people built for it can only be compared fairly with teams made under the same rules."""
        self.game, self.spec = game, tournament.load(f"{game}-climb")
        self.rules = rules or self.spec["rules"]["simulator"]
        self.book = rules
        self.level = 100 if rules else self.spec["rules"]["level"]
        self.size = size or self.spec["teams"]["size"]
        x = facts(self.rules)
        # A ban holds for every form of the Pokémon.
        banned = {
            s["number"]
            for s in x["species"]
            if not rules and s["name"] in self.spec["teams"]["banned"]
        }
        self.gen, self.items, self.natures = x["gen"], x["items"], x["natures"]
        self.attacks, self.bends = x["attacks"], x["bends"]
        self.hidden = x["hidden"]
        # Before Ruby they are a gene still.
        self.free = bool(rules) and self.gen > 2
        self.species = {s["name"]: s for s in x["species"] if s["number"] not in banned}
        # What people use on each Pokémon, if `learn` was told, and the share of new parts that are drawn from it.
        self.habits: dict[str, dict[str, dict]] = {}
        self.hint = 0.0
        self.referee = Worker(battles.DEPS)
        # Python keeps a forgotten process and its pipes, so it would wait for requests as long as the run lasts.
        weakref.finalize(self, self.referee.close)

    def learn(self, file: Path) -> None:
        """Reads how often people have each part on each Pokémon: Smogon's monthly statistics as compact JSON. Parts that this game does not have are left out."""
        of, items = json.loads(file.read_text())["pokemon"], {plain(x): x for x in self.items}
        natures, types = {plain(x): x for x in self.natures}, {plain(x): x for x in self.hidden}
        known = {plain(k): v for k, v in of.items()}
        for name, s in self.species.items():
            if not (x := known.get(plain(name))):
                continue
            abilities = {plain(a): a for a in s["abilities"]}
            kinds = {types[k[11:]]: n for k, n in x["moves"].items() if k.startswith("hiddenpower") and k[11:] in types}  # fmt: skip
            moves = {k: n for k, n in x["moves"].items() if k in s["moves"] and k != "hiddenpower"}
            if kinds and "hiddenpower" in s["moves"]:
                moves["hiddenpower"] = sum(kinds.values())
            nature, evs = Counter(), Counter()
            for spread, n in x["spreads"].items():
                kind, points = spread.split(":")
                nature[natures[plain(kind)]] += n
                evs[tuple(map(int, points.split("/")))] += n
            self.habits[name] = dict(move=moves, ivs=kinds, nature=nature, evs=evs,
                                     item={items[k]: n for k, n in x["items"].items() if k in items}, ability={abilities[k]: n for k, n in x["abilities"].items() if k in abilities})  # fmt: skip

    def habit(self, rng, member: dict, part: str) -> dict | None:
        """The member with this part as people have it, each as often as they do, or nothing if they have nothing else there."""
        of, new = self.habits[member["species"]], dict(member)
        has = {"move": member["moves"], "evs": [tuple(member["evs"].values())]}.get(part)
        if has is None:
            has = [self.kind(member["ivs"]) if part == "ivs" else member[part]]
        some = {k: n for k, n in of[part].items() if k not in has}
        if not some or (part == "ivs" and "hiddenpower" not in member["moves"]):
            return None
        odds = np.array([*some.values()], float)
        came = [*some][rng.choice(len(some), p=odds / odds.sum())]
        if part == "move":
            new["moves"] = [*member["moves"]]
            new["moves"][rng.integers(len(new["moves"]))] = came
            if came == "hiddenpower":
                odds = np.array([*of["ivs"].values()], float)
                new["ivs"] = dict(self.hidden[[*of["ivs"]][rng.choice(len(odds), p=odds / odds.sum())]])  # fmt: skip
        elif part == "ivs":
            new["ivs"] = dict(self.hidden[came])
        else:
            new[part] = dict(zip(STATS, came, strict=True)) if part == "evs" else came
        return new

    def number(self, member: dict) -> int:
        """All forms of a Pokémon have one number."""
        return self.species[member["species"]]["number"]

    def faults(self, member: dict) -> list:
        return self.referee.ask(job="legal", rules=self.rules, team=[member])

    def stats(self, member: dict) -> list[float]:
        """What the game makes of species, level, nature, training and inborn values."""
        base, bend, level = self.species[member["species"]]["stats"], self.bends[member["nature"]], member["level"]  # fmt: skip
        out = []
        for s in STATS:
            x = (2 * base[s] + member["ivs"][s] + member["evs"][s] // 4) * level // 100
            bent = 1 + 0.1 * ((s == bend.get("plus")) - (s == bend.get("minus")))
            out.append(x + level + 10 if s == "hp" else (x + 5) * bent)
        return out

    def numbers(self, team: list[dict]) -> list[float]:
        """The team in numbers of the game, without a judgement: the mean stats, and how hard members hit with their strongest attack, with an average move, and how many
        moves are attacks."""
        rows = []
        for m in team:
            stats = dict(zip(STATS, self.stats(m), strict=True))
            types = self.species[m["species"]]["types"]
            hits = [x["power"] * stats[x["stat"]] * (1.5 if x["type"] in types else 1) if (x := self.attacks.get(k)) else 0.0 for k in m["moves"]]  # fmt: skip
            rows.append([*stats.values(), max(hits), sum(hits) / 4, sum(h > 0 for h in hits)])
        return np.mean(rows, 0).tolist()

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

    def kind(self, ivs: dict) -> str:
        """The type that Hidden Power has with these inborn values."""
        return KINDS[sum((ivs[s] & 1) << i for i, s in enumerate(BITS)) * 15 // 63]

    def settle(self, member: dict) -> dict:
        """Where inborn values are free, the member with the best ones for its moves. Hidden Power keeps its type."""
        if not self.free:
            return member
        if "hiddenpower" not in member["moves"]:
            return member | dict(ivs=dict.fromkeys(STATS, 31))
        # What people choose may differ by a point from the list, for speed say.
        if min(member["ivs"].values()) >= 30:
            return member
        return member | dict(ivs=dict(self.hidden[self.kind(member["ivs"])]))

    def member(self, rng) -> dict:
        """A random legal member. Every species is equally likely."""
        name = str(rng.choice([*self.species]))
        s = self.species[name]
        while True:
            moves = rng.choice(s["moves"], min(4, len(s["moves"])), replace=False).tolist()
            m = dict(name="", species=name, moves=moves, item=s["item"] or str(rng.choice(self.items)), ability=str(rng.choice(s["abilities"])), nature=str(rng.choice(self.natures)),
                     evs=self.evs(rng), ivs=self.ivs(rng), gender=str(rng.choice(s["genders"])) if self.gen > 2 else "", level=self.level, shiny=False)  # fmt: skip
            m = self.settle(m)
            if not self.faults(m):
                return m
            # Some species have no legal set at this level at all, so draw another one now and then.
            if rng.random() < 0.1:
                return self.member(rng)

    def vary(
        self, rng, member: dict, others: list[dict] | None = None
    ) -> tuple[dict, str, int | None]:
        """The member with one part changed, which part, and the place in `others` of the one that had it. The part comes from one of `others` or is new. New training and inborn values are a small step."""
        s = self.species[member["species"]]
        for _ in range(30):
            part, new = str(rng.choice(PARTS, p=OFTEN)), dict(member)
            source = int(rng.integers(len(others))) if others and rng.random() < BORROW else None
            of = None if source is None else others[source]  # ty: ignore[not-subscriptable]
            if (
                of is None
                and member["species"] in self.habits
                and self.hint
                and rng.random() < self.hint
            ):
                new = self.habit(rng, member, part)
                if new and (new := self.settle(new)) != member and not self.faults(new):
                    return new, part, source
                continue
            if self.free and part == "ivs":
                # All there is to choose is the type of Hidden Power.
                if not all("hiddenpower" in x["moves"] for x in (member, of or member)):
                    continue
                now = self.kind(member["ivs"])
                to = self.kind(of["ivs"]) if of else str(rng.choice([k for k in self.hidden if k != now]))  # fmt: skip
                if to == now:
                    continue
                new["ivs"] = dict(self.hidden[to])
                if self.faults(new):
                    continue
                return new, part, source
            if of and part != "move":
                if part == "ability" and of[part] not in s["abilities"]:
                    continue
                new[part] = of[part]
            elif part == "move":
                left = [x for x in (of or s)["moves"] if x in s["moves"] and x not in member["moves"]]  # fmt: skip
                if not left:
                    continue
                new["moves"] = [*member["moves"]]
                came = str(rng.choice(left))
                new["moves"][rng.integers(len(new["moves"]))] = came
                if self.free and came == "hiddenpower":
                    new["ivs"] = of["ivs"] if of else self.ivs(rng)
            elif part == "evs" and self.gen > 2:
                # Some points of one stat go to another.
                a, b = rng.permutation(STATS)[:2]
                most = min(member["evs"][a], 252 - member["evs"][b]) // 4
                if most < 1:
                    continue
                step = 4 * int(rng.integers(1, most + 1))
                new["evs"] = member["evs"] | {str(a): member["evs"][a] - step, str(b): member["evs"][b] + step}  # fmt: skip
            elif part == "ivs" and self.gen > 2:
                new["ivs"] = member["ivs"] | {str(rng.choice(STATS)): int(rng.integers(32))}
            elif part in ("evs", "ivs"):
                new[part] = getattr(self, part)(rng)
            else:
                new[part] = str(rng.choice({"item": self.items, "ability": s["abilities"], "nature": self.natures}[part]))  # fmt: skip
            new = self.settle(new)
            if new != member and not self.faults(new):
                return new, part, source
        return member, "", None

    def blend(self, rng, a: dict, b: dict) -> dict:
        """A child of two members of one species: each part from either, if the whole is legal."""
        for _ in range(10):
            new = {k: (a, b)[rng.integers(2)][k] for k in a}
            new["moves"] = rng.choice(sorted({*a["moves"], *b["moves"]}), len(a["moves"]), replace=False).tolist()  # fmt: skip
            if self.gen > 2:
                new["ivs"] = {s: (a, b)[rng.integers(2)]["ivs"][s] for s in STATS}
            if self.free:
                having = [x for x in (a, b) if "hiddenpower" in x["moves"]] or [a]
                new["ivs"] = having[rng.integers(len(having))]["ivs"]
                new = self.settle(new)
            if not self.faults(new):
                return new
        return self.settle(a)

    def team(self, rng) -> list[dict]:
        out: list = []
        while len(out) < self.size:
            m = self.member(rng)
            if self.number(m) not in [self.number(x) for x in out]:
                out.append(m)
        return out

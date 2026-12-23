"""Gen III level-50 builds. Draw the specimen first, without looking at its strength."""

import random
from collections import Counter

from pokemon.emerald_eligibility import validate
from pokemon.emerald_encounters import _data, _finish, _Rng
from pokemon.overnight import ask, dump
from pokemon.p12_panel import display
from pokemon.p69_pool import Pool
from pokemon.stat_goals import STATS, stat_value

ITEMS = (
    "",
    "Lum Berry",
    "Leftovers",
    "Sitrus Berry",
    "Shell Bell",
    "Choice Band",
    "Quick Claw",
    "Chesto Berry",
    "Leppa Berry",
    "Scope Lens",
    "Focus Band",
    "King's Rock",
    "Bright Powder",
    "White Herb",
    "Mental Herb",
    "Cheri Berry",
    "Pecha Berry",
    "Rawst Berry",
    "Aspear Berry",
    "Persim Berry",
    "Oran Berry",
    "Macho Brace",
)
BLOCKS = (("nature", "gender", "ability", "ivs"), ("moves",), ("item",), ("evs",))


def training(r):
    # Uniform partitions conditional on the budget, mixed with focused and untrained draws.
    mode = r.randrange(10)
    if mode == 0:
        return dict.fromkeys(STATS, 0)
    if mode <= 2:
        return dict(zip(STATS, r.sample([252, 252, 6, 0, 0, 0], 6), strict=True))
    total = 510 if mode < 6 else r.randint(0, 510)
    while True:
        cuts = [-1, *sorted(r.sample(range(total + 5), 5)), total + 5]
        values = [b - a - 1 for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
        if max(values) <= 255:
            return dict(zip(STATS, values, strict=True))


def key(team):
    return dump([dict(m, moves=sorted(m["moves"])) for m in team])


def leaders(builds, ids):
    return sorted(ids, key=lambda i: (-sum(builds[i]["rank"]), i))[:2]


class Sampler:
    def __init__(self, root, proc, names):
        self.pool = Pool(root, names)
        self.species = _data(str(root))[2]
        self.proc = proc
        self.info = ask(proc, dict(names=names))
        self.rejected = Counter()

    def specimen(self, r, n):
        token = self.pool.tokens[n]
        while True:
            state = r.getrandbits(32)
            rolls = _Rng(state)
            pid = rolls.pid()
            if n in ("Dustox", "Beautifly") and ((pid >> 16) % 10 < 5) != (n == "Beautifly"):
                continue
            mon = _finish(self.species, token, 50, pid, rolls, state)
            if not all(iv == 31 for iv in mon["ivs"].values()):
                return dict(
                    nature=mon["nature"],
                    gender=mon["gender"],
                    ability=display(mon["ability"]),
                    ivs=mon["ivs"],
                ), state

    def member(self, r, n):
        specimen, state = self.specimen(r, n)
        moves = self.pool.moves[n]
        return dict(
            species=n,
            level=50,
            happiness=255,
            **specimen,
            moves=r.sample(moves, min(4, len(moves))),
            item=r.choice(ITEMS),
            evs=training(r),
        ), state

    def cross(self, r, parents):
        inherited, team, states = [], [], []
        for j in range(3):
            mask = r.choices([0, 1], k=4)
            m = parents[0]["team"][j].copy()
            for k, fields in enumerate(BLOCKS):
                for field in fields:
                    m[field] = parents[mask[k]]["team"][j][field]
            states.append(parents[mask[0]]["states"][j])
            team.append(m)
            inherited.append(mask)
        before = key(team)
        slot = r.randrange(3)
        if len({parent for i, mask in enumerate(inherited) if i != slot for parent in mask}) < 2:
            return None
        op = r.choice(("move", "moveset", "item", "training", "specimen", "member"))
        m = team[slot]
        n = m["species"]
        moves = self.pool.moves[n]
        if op == "move":
            options = [x for x in moves if x not in m["moves"]]
            if options:
                m["moves"] = m["moves"].copy()
                m["moves"][r.randrange(len(m["moves"]))] = r.choice(options)
        elif op == "moveset":
            m["moves"] = r.sample(moves, min(4, len(moves)))
        elif op == "item":
            m["item"] = r.choice(ITEMS)
        elif op == "training":
            m["evs"] = training(r)
        elif op == "specimen":
            new, states[slot] = self.specimen(r, n)
            m.update(new)
        else:
            team[slot], states[slot] = self.member(r, n)
        if key(team) == before:
            return None
        return dict(team=team, states=states, slot=slot, op=op, inherited=inherited)

    def propose(self, row, stage, arm, count):
        r = random.Random(f"P69-{row['i']}-{stage}-{arm}")
        builds = row["builds"]
        seen = {key(b["team"]) for b in builds}
        parents = leaders(builds, row["populations"]["evolved"][-1]) if arm == "evolved" else []
        added = []
        for _ in range(2000):
            if parents:
                candidate = self.cross(r, [builds[j] for j in parents])
                if not candidate:
                    self.rejected["no_change"] += 1
                    continue
            else:
                trio = [self.member(r, n) for n in row["names"]]
                candidate = dict(team=[m for m, s in trio], states=[s for m, s in trio], op=arm)
            team = candidate["team"]
            identity = key(team)
            items = [m["item"] for m in team if m["item"]]
            if len(items) != len(set(items)):
                self.rejected["item"] += 1
                continue
            if identity in seen:
                self.rejected["duplicate"] += 1
                continue
            if not self.pool.valid(team):
                self.rejected["resources"] += 1
                continue
            validate(team)
            if not ask(self.proc, dict(teams=[team], level=50))[0]:
                self.rejected["validator"] += 1
                continue
            stats = [
                {
                    k: stat_value(
                        k,
                        self.info[m["species"]]["base"][k],
                        m["ivs"][k],
                        m["evs"][k],
                        50,
                        m["nature"],
                    )
                    for k in STATS
                }
                for m in team
            ]
            seen.add(identity)
            added.append(len(builds))
            builds.append(dict(**candidate, stats=stats, parents=parents))
            if len(added) == count:
                return added
        raise ValueError(f"Exhausted proposals for {row['names']}: {self.rejected}")


def populate(row, sampler, stage):
    if not stage:
        ids = sampler.propose(row, stage, "founder", 4)
        for arm in ("evolved", "random"):
            row["populations"][arm].append(ids.copy())
        return ids
    new = []
    for arm in ("evolved", "random"):
        history = row["populations"][arm]
        elite = leaders(row["builds"], history[-1])[0]
        ids = sampler.propose(row, stage, arm, 3)
        history.append([elite, *ids])
        new.extend(ids)
    return new

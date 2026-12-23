"""Edit presets in place or combine retained builds within a fixed species lineup."""

import random

from pokemon.emerald_eligibility import validate
from pokemon.overnight import ask
from pokemon.p69 import ARMS
from pokemon.p69_analysis import identity
from pokemon.p69_builds import BLOCKS, ITEMS, Sampler, leaders, training
from pokemon.scale_audit import verify
from pokemon.stat_goals import STATS, stat_value


def friendship(moves):
    return 0 if "Frustration" in moves and "Return" not in moves else 255


class Refinement(Sampler):
    def accepted(self, team):
        items = [m["item"] for m in team if m["item"]]
        if len(items) != len(set(items)):
            self.rejected["item"] += 1
            return False
        if not self.pool.valid(team):
            self.rejected["resources"] += 1
            return False
        validate(team)
        if not ask(self.proc, dict(level=50, teams=[team]))[0]:
            self.rejected["validator"] += 1
            return False
        return True

    def stats(self, team):
        return [
            {
                s: stat_value(
                    s, self.info[m["species"]]["base"][s], m["ivs"][s], m["evs"][s], 50, m["nature"]
                )
                for s in STATS
            }
            for m in team
        ]

    def preset(self, source):
        team = []
        for mon in source:
            n = mon["species"]
            ratio = self.species[self.pool.tokens[n]][0]
            # A species uses the same preset specimen across all lineups.
            draw = random.Random(f"P71-gender-{n}").randrange(256)
            gender = "N" if ratio == 255 else "F" if ratio == 254 or draw < ratio else "M"
            moves = [v.replace("-", " ") for v in mon["moves"]]
            verify(set(moves) <= set(self.pool.moves[n]), f"Missing route for {n}")
            team.append(dict(mon, gender=gender, moves=moves, happiness=friendship(moves)))
        verify(self.accepted(team), "Invalid starting preset")
        return dict(
            team=team,
            op="preset",
            parents=[],
            slot=None,
            inherited=None,
            states=[None] * 3,
            stats=self.stats(team),
        )

    def proposal(self, r, builds, parents):
        slot = r.randrange(3)
        team = [m.copy() for m in builds[parents[0]]["team"]]
        states = builds[parents[0]]["states"].copy()
        masks = None
        if len(parents) == 2:
            masks = [r.choices([0, 1], k=4) for _ in range(3)]
            if len({v for j, mask in enumerate(masks) if j != slot for v in mask}) < 2:
                return None
            for j, mask in enumerate(masks):
                for a, fields in enumerate(BLOCKS):
                    for field in fields:
                        team[j][field] = builds[parents[mask[a]]]["team"][j][field]
                states[j] = builds[parents[mask[0]]]["states"][j]
                team[j]["happiness"] = friendship(team[j]["moves"])
        before = identity(team)
        m = team[slot]
        n = m["species"]
        op = r.choice(("move", "move", "move", "item", "training", "specimen"))
        if op == "move":
            options = [a for a in self.pool.moves[n] if a not in m["moves"]]
            if not options:
                return None
            change = r.choice(options)
            moves = m["moves"].copy()
            if len(moves) < 4:
                moves.append(change)
            else:
                moves[r.randrange(4)] = change
            m.update(moves=moves, happiness=friendship(moves))
        elif op == "item":
            m["item"] = r.choice(ITEMS)
        elif op == "training":
            m["evs"] = training(r)
        else:
            specimen, states[slot] = self.specimen(r, n)
            m.update(specimen)
        if identity(team) == before:
            return None
        return dict(team=team, states=states, parents=parents, slot=slot, op=op, inherited=masks)

    def fresh(self, r, builds, parents, seen):
        for _ in range(2000):
            b = self.proposal(r, builds, parents)
            if not b:
                self.rejected["no_change"] += 1
                continue
            key = identity(b["team"])
            if key in seen:
                self.rejected["duplicate"] += 1
                continue
            if self.accepted(b["team"]):
                seen.add(key)
                b["stats"] = self.stats(b["team"])
                return b
        raise ValueError("Proposal limit exceeded")

    def populate(self, row, stage):
        builds = row["builds"]
        seen = {identity(b["team"]) for b in builds}
        i = row["i"]
        if stage == 0:
            r = random.Random(f"P71-{i}-shared")
            builds.extend(self.fresh(r, builds, [0], seen) for _ in range(3))
            row["populations"] = {arm: [list(range(4))] for arm in ARMS}
            return list(range(4))
        previous = {arm: leaders(builds, row["populations"][arm][-1]) for arm in ARMS}
        children = {}
        for arm in random.Random(f"P71-priority-{i}-{stage}").sample(ARMS, 2):
            parents = previous[arm] if arm == "evolved" else [0]
            r = random.Random(f"P71-{i}-{stage}-{arm}")
            children[arm] = [self.fresh(r, builds, parents, seen) for _ in range(3)]
        start = len(builds)
        for arm in ARMS:
            ids = list(range(len(builds), len(builds) + 3))
            builds.extend(children[arm])
            row["populations"][arm].append([previous[arm][0], *ids])
        return list(range(start, len(builds)))


def shortlist(row):
    return {
        arm: [0, *leaders(row["builds"], {i for ids in pops for i in ids if i})]
        for arm, pops in row["populations"].items()
    }


def winners(row):
    return {
        arm: min(ids, key=lambda i: (-sum(row["select"][str(i)]), i))
        for arm, ids in shortlist(row).items()
    }

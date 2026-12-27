"""From parents to child: who breeds, mating, and one change, for the genome of a player and for that of a team."""

from collections import Counter

import numpy as np

from pokemon.evolve import grow
from pokemon.evolve.arena import Arena

# What each island sets for itself: how much likelier one more round won makes a parent, the chance that a pair stays together, that a child changes at all, that the
# change is in the player rather than the team, and the weight of each kind of change. Never below LEAST, as most changes hurt and rates would shrink to nothing.
SETTINGS = {
    "pull": 4.0,
    "pair": 0.3,
    "change": 0.8,
    "player": 0.7,
    **dict.fromkeys(grow.CHANGES, 1.0),
}
LEAST, SHIFT = 0.1, 0.4
# Genes of an entity that do nothing.
DUMMIES = 20
# The share of new Pokémon among the changes of a team. The others change one part of a member.
MEMBER = 0.3
# The share of changes of a team that only let another one begin.
LEAD = 0.1
# With a language model, the share of changes that stay random all the same.
BLIND = 0.5


def parents(rng, play: dict, team: dict, pull: float) -> tuple[tuple, tuple, int]:
    """Two for the player of a child, drawn by what players did, two for its team, drawn by what teams did, and one by both, for a pair that stays together.

    Each genome has parents of its own. With one parent drawn by its player, one by its team, and both genomes mated from the two, children were
    no better than the middle of a good and an average parent.
    """

    def draw(by: dict, count: int) -> tuple:
        p = np.array([pull**x for x in by.values()])
        return tuple(rng.choice([*by], count, replace=False, p=p / p.sum()).tolist())

    return draw(play, 2), draw(team, 2), draw({i: (play[i] + team[i]) / 2 for i in play}, 1)[0]


def settings(rng, old: dict) -> dict:
    """The same settings, each a little changed."""
    new = {k: v * float(np.exp(rng.normal(0, SHIFT))) for k, v in old.items()}
    top = {"pull": 16.0, "pair": 0.9, "change": 1.0, "player": 0.9}
    low = {"pull": 1.5, "change": 0.4}
    return {k: round(min(max(v, low.get(k, LEAST)), top.get(k, 10.0)), 3) for k, v in new.items()}


class Breeder:
    def __init__(self, arena: Arena, grower: grow.Grower, luck: bool = False):
        self.arena, self.grower, self.rng, self.games, self.luck = arena, grower, grower.rng, arena.games, luck  # fmt: skip
        # Branches from a language model that wait for a child, each with the one that it is to replace.
        self.ideas: list[tuple] = []
        # What was meant to happen and what did, for the alarms.
        self.meant: Counter = Counter()

    def idea(self, tree: list) -> list[tuple[list, dict]]:
        """The next branch that the language model wrote, in place of the one that it was written for, if this player has that."""
        if not self.ideas or self.rng.random() < BLIND:
            return []
        old, new = self.ideas.pop(0)
        places = [at for at, x, scope in grow.walk(tree) if x == old and grow.free(new) <= {*scope}]
        if not places:
            # Another child may have it.
            self.ideas.append((old, new))
            return []
        at = self.grower.pick(places)
        child = grow.put(tree, at, new)
        return [(child, dict(kind="idea", at=[*at], old=grow.show(old), new=grow.show(new)))]

    def telling(self, tree: list, now: dict, tries: int = 8) -> tuple[list, dict, list[dict]]:  # fmt: skip
        """A change after which the player chooses otherwise in some recorded position. Most random changes do nothing, and a tournament cannot tell them apart.

        Also what the change was, and all that were tried.
        """
        weights = {k: now[k] for k in grow.CHANGES}
        ideas = self.idea(tree)
        some = ideas + [self.grower.mutate(tree, weights) for _ in range(tries)]
        before, *after = map(np.array, self.arena.chosen([tree, *(t for t, _ in some)]))
        share = np.array([np.mean(x != before) for x in after])
        first = bool(ideas and share[0])
        # A change of twice as many choices is half as likely. Of 105 children with over 40% of their choices changed, 90% were much worse than their parent and 3%
        # better. With up to 2% changed, 2% were much worse and 39% better.
        chance = np.divide(1, share, out=np.zeros(len(share)), where=share > 0)
        if first or not chance.any():
            chance = np.eye(len(some))[0]
        chance /= chance.sum()
        n = int(self.rng.choice(len(some), p=chance))
        tried = [x | dict(changes=round(100 * s, 1), chance=round(100 * p, 1), took=k == n) for k, ((_, x), s, p) in enumerate(zip(some, share.tolist(), chance.tolist(), strict=True))]  # fmt: skip
        return *some[n], tried

    def team(self, game: str, a: list[dict], b: list[dict]) -> list[dict]:
        """As many members, two in three from `a`, the better team. Where both have the same Pokémon, a child of the two takes its place."""
        u, rng = self.games[game], self.rng
        pool = {u.number(m): m for m in b}
        for m in a:
            n = u.number(m)
            same = n in pool and pool[n]["species"] == m["species"] and pool[n] != m
            pool[n] = u.blend(rng, m, pool[n]) if same else m
        first = rng.permutation([u.number(m) for m in a])[: round(len(a) * 2 / 3)].tolist()
        rest = rng.permutation([n for n in pool if n not in first])[: len(a) - len(first)].tolist()
        # Everyone from `a` keeps its place, as the first one begins the battle.
        places = [u.number(m) for m in a]
        new = [n for n in rest if n not in places]
        return [pool[n if n in first or n in rest else new.pop()] for n in places]

    def vary(self, game: str, team: list[dict], near: list[dict]) -> tuple[list[dict], str, dict]:
        """The team with one new Pokémon, one new part for a member, or another one that begins. Also what that was in words and as data.

        Parts can come from the teams of `near`, the entities of the island.
        """
        u, rng, out = self.games[game], self.rng, [*team]
        if len(out) > 1 and rng.random() < LEAD:
            place = int(rng.integers(1, len(out)))
            out[0], out[place] = out[place], out[0]
            return out, f"{out[0]['species']} begins", dict(kind="begins", places=[0, place])
        for _ in range(50):
            place = int(rng.integers(len(out)))
            if rng.random() < MEMBER:
                new = u.member(rng)
                if u.number(new) not in [u.number(m) for i, m in enumerate(out) if i != place]:
                    out[place], was = new, out[place]
                    return out, f"new {new['species']}", dict(kind="new Pokémon", place=place, was=was, now=new)  # fmt: skip
            else:
                there = [(e["id"], m) for e in near for m in e["teams"][game]]
                new, part, source = u.vary(rng, out[place], [m for _, m in there])
                if part:
                    key, was = "moves" if part == "move" else part, out[place]
                    out[place] = new
                    of = None if source is None else dict(entity=there[source][0], species=there[source][1]["species"])  # fmt: skip
                    return out, f"{new['species']} new {part}", dict(kind="new part", place=place, part=part, was=was[key], now=new[key], copied_from=of)  # fmt: skip
        return out, "nothing", {}

    def happens(self, what: str, chance: float, coins: list[dict]) -> bool:
        """A coin, which goes to `coins` and which the alarms check afterwards."""
        self.meant[what, "tries"] += 1
        self.meant[what, "expected"] += chance
        came = bool(self.rng.random() < chance)
        coins.append(dict(what=what, chance=chance, came=came))
        return came

    def child(self, everyone: list[dict], players: tuple, teamed: tuple, whole: int, generation: int, now: dict, near: list[dict]) -> dict:  # fmt: skip
        """What a new entity is made of, with the settings `now`. `birth` has all that happened, so that the child can be worked out again from its parents."""
        how, coins, tried, team_change = [], [], [], {}
        pair = self.happens("pair stays together", now["pair"], coins)
        if pair:
            players = teamed = (whole, whole)
            a = b = everyone[whole]
            tree, teams, genes = a["tree"], a["teams"], []
            mated = tree
            how.append(f"player and team of #{whole}")
        else:
            a, b = (everyone[i] for i in players)
            tree, genes = self.grower.mate(a["tree"], b["tree"])
            mated = tree
            # Before any change, so that the change falls on something that matters.
            tree = grow.simplify(tree)
            first, second = sorted((everyone[i] for i in teamed), key=lambda e: 0 if self.luck else -e["power"][generation - 1])  # fmt: skip
            teams = {g: self.team(g, first["teams"][g], second["teams"][g]) for g in self.games}
            how.append(f"player of #{a['id']} with {sum(x['fate'] == 'taken' for x in genes)} of {len(genes)} differences from #{b['id']}, team of #{first['id']} and #{second['id']}")  # fmt: skip
        mutation, varied = dict(kind="none", old="", new=""), ""
        tidied, joined = tree, teams
        if self.happens("change", now["change"], coins):
            if self.happens("change in the player", now["player"], coins):
                tree, mutation, tried = self.telling(tree, now)
                how.append(f"{mutation['kind']} {mutation['old']} -> {mutation['new']}")
                self.meant["change in the player", "done"] += mutation["kind"] != "none"
            else:
                g = self.grower.pick([*self.games])
                new, varied, team_change = self.vary(g, teams[g], near)
                team_change = dict(game=g) | team_change
                teams = teams | {g: new}
                how.append(f"{g}: {varied}")
            self.meant["change", "done"] += mutation["kind"] != "none" or varied not in ("", "nothing")  # fmt: skip
        self.meant["pair stays together", "done"] += pair
        self.meant["difference taken", "tries"] += len(genes)
        self.meant["difference taken", "expected"] += len(genes) / 2
        self.meant["difference taken", "done"] += sum(x["fate"] == "taken" for x in genes)
        birth = dict(settings=now, coins=coins, mated=grow.show(mated), tidied=grow.show(tidied), changes_tried=tried,
                     team_better=None if pair else first["id"], team_other=None if pair else second["id"], teams_mated=joined, team_change=team_change)  # fmt: skip
        dummies = [x if self.rng.random() < 0.5 else y for x, y in zip(a["dummies"], b["dummies"], strict=True)]  # fmt: skip
        if mutation["kind"] != "none":
            # A new dummy beside each new gene, so that both have had the same time to spread.
            dummies[self.rng.integers(DUMMIES)] = f"{len(everyone)}.new"
        return dict(tree=tree, teams=teams, generation=generation, parents=tuple(dict.fromkeys((*players, *teamed))), how="; ".join(how), player_parents=[*dict.fromkeys(players)], team_parents=[*dict.fromkeys(teamed)], genes=genes, mutation=mutation, team_mutation=varied, dummies=dummies, birth=birth)  # fmt: skip

    def alarms(self) -> list[str]:
        """What happened much more or less often than it should. By luck alone there is one in some thousand runs."""
        out = []
        for what in dict.fromkeys(k for k, _ in self.meant):
            n, want, did = (self.meant[what, k] for k in ("tries", "expected", "done"))
            spread = (want * (1 - want / n)) ** 0.5 if n else 0
            if abs(did - want) > 4 * spread + 1:
                out.append(f"{what}: {did} of {n}, but {want:.0f} expected")
        return out

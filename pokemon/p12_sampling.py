"""Explicit species-first proposal distribution for the fixed P12 specimen catalog."""

from itertools import product
from math import perm

from pokemon.mating import complement, distance, transfer
from pokemon.overnight import GOALS, ITEMS, Box


class FairBox(Box):
    """Uniform ordered species, then uniform realized builds within each species.

    Nature, ability, IVs and the move catalog retain Box's fixed-specimen scope.
    Probability describes independent draws, before any uniqueness rejection.
    """

    def __init__(self, root):
        super().__init__(root)
        self.item_tuples = tuple(
            row
            for row in product(ITEMS, repeat=3)
            if len([x for x in row if x]) == len({x for x in row if x})
        )
        self.options = {}
        for name in self.names:
            unique = {}
            for goal, move in product(range(len(GOALS)), self.available[name]):
                gene = (name, goal, "", move)
                mon, _ = self.materialize(gene)
                key = (tuple(mon["moves"]), tuple(sorted(mon["evs"].items())))
                unique.setdefault(key, gene)
            self.options[name] = tuple(unique.values())

    def draw(self, rng, known=False):
        if known:
            raise ValueError("P12 excludes archive founders")
        names = rng.sample(self.names, 3)
        items = rng.choice(self.item_tuples)
        genes = []
        for name, item in zip(names, items, strict=True):
            n, g, _, m = rng.choice(self.options[name])
            genes.append((n, g, item, m))
        return (*genes, "damage")

    def probability(self, team):
        """Probability mass of a canonical team in one independent draw."""
        if len(team) != 4 or team[3] != "damage":
            return 0.0
        if len({g[0] for g in team[:3]}) != 3:
            return 0.0
        if tuple(g[2] for g in team[:3]) not in self.item_tuples:
            return 0.0
        denominator = perm(len(self.names), 3) * len(self.item_tuples)
        for n, g, _, m in team[:3]:
            if (n, g, "", m) not in self.options.get(n, ()):
                return 0.0
            denominator *= len(self.options[n])
        return 1 / denominator

    def change(self, team, rng):
        """Replace one member with a different legal build, preserving teammates."""
        slot = rng.randrange(3)
        others = [g for i, g in enumerate(team[:3]) if i != slot]
        names = (
            [team[slot][0]]
            if rng.random() < 0.5
            else [n for n in self.names if n not in {g[0] for g in others}]
        )
        items = [x for x in ITEMS if not x or x not in {g[2] for g in others}]
        # Conditioning a proposal on change does not erase another held item.
        while True:
            n, g, _, m = rng.choice(self.options[rng.choice(names)])
            gene = (n, g, rng.choice(items), m)
            if gene != team[slot]:
                return (*team[:slot], gene, *team[slot + 1 :])

    def cross(self, team, parents, rng, profiles, mode):
        """Rank children using all compatible donors, resolving ties uniformly.

        Donor multiplicity cannot increase a child's chance of being proposed.
        Each child receives its best donor score before child ties are drawn.
        """
        if mode not in ("near", "far", "cover", "random"):
            raise ValueError("Unknown mating preference")
        children = {}
        for donor in sorted(set(parents)):
            if donor == team:
                continue
            for slot in range(3):
                for gene in donor[:3]:
                    child = transfer(team, slot, gene)
                    if child is not None and child != team:
                        children.setdefault(child, set()).add(donor)
        if not children:
            return None
        choices = []
        for child, group in sorted(children.items()):
            donors = sorted(group)
            value = 0
            if mode != "random" and team in profiles:
                if any(d not in profiles for d in donors):
                    raise ValueError("Missing donor profile")
                metric = complement if mode == "cover" else distance
                values = [metric(profiles[team], profiles[d]) for d in donors]
                target = min(values) if mode == "near" else max(values)
                donors = [d for d, v in zip(donors, values, strict=True) if v == target]
                value = -target if mode == "near" else target
            choices.append((value, child, donors))
        best = max(v for v, _, _ in choices)
        _, child, donors = rng.choice([c for c in choices if c[0] == best])
        return child, rng.choice(donors)

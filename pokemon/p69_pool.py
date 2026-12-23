"""Broad level-50 Emerald teaching pools with joint finite-resource allocation.

Egg donor feasibility and simultaneous move legality require a separate checker.
Prior-stage evolution and breeding are assumed possible within the declared save.
Repeatable BP, money, weekly and Pickup resources have no preparation-time limit.
"""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from pokemon.emerald_pool import name
from pokemon.move_inventory import inventory
from pokemon.move_routes import _compatible, _paths, routes
from pokemon.move_sources import load


def display(token):
    return {
        "SMELLING_SALT": "Smelling Salts",
        "FAINT_ATTACK": "Feint Attack",
        "VICE_GRIP": "Vise Grip",
    }.get(token, token.replace("_", " ").title())


class Pool:
    def __init__(self, root, names):
        root = Path(root)
        self._cached_valid = lru_cache(maxsize=32768)(self._valid)
        self.sources = load(root)
        self.inventory = inventory(root)
        self.tokens = {name(k): k for k in self.sources}
        self.moves = {}
        self.options = {}
        self.scarce = {}
        conditional = 0
        for resources in self.inventory.values():
            for token, resource in resources.items():
                if not resource["repeatable"]:
                    self.scarce[display(token)] = resource["id"]
        all_moves = re.findall(
            r"^#define MOVE_(\w+)\s+\d+\s*$", (root / "include/constants/moves.h").read_text(), re.M
        )
        for species in sorted(names):
            target = self.tokens[species]
            stages = {stage for path in _paths(self.sources, target) for stage, _, _ in path}
            tokens = set()
            for stage in stages:
                data = self.sources[stage]
                tokens.update(m for _, m in data["levels"])
                for kind in ("machines", "tutors", "eggs"):
                    tokens.update(data[kind])
            choices = {}
            if species == "Smeargle":
                choices = {
                    display(m): [None] for m in all_moves if m not in ("NONE", "STRUGGLE", "SKETCH")
                }
            else:
                for token in sorted(tokens):
                    found = routes(self.sources, self.inventory, target, 50, [token])[0]["routes"]
                    found = [
                        r
                        for r in found
                        if r["resource"] is None
                        or r["resource"].get("availability", "").startswith("verified")
                    ]
                    if found:
                        choices[display(token)] = found
                        conditional += all(r["conditional"] for r in found)
            if not choices:
                raise ValueError("Empty move pool " + species)
            self.moves[species] = sorted(choices)
            self.options[species] = choices
        self.summary = dict(
            species=len(self.moves),
            moves=sum(map(len, self.moves.values())),
            conditional_move_options=conditional,
            per_species={n: len(v) for n, v in self.moves.items()},
            scarce_resources=self.scarce,
            assumptions=[
                "One copy per nonrepeatable TM or tutor per save",
                "Unlimited repeatable resources, including BP, money, weekly gifts and rare high-level Pickup",
                "Egg moves require feasible donors and combinations; separate validator required",
                "Stone, friendship and prior-stage evolution routes assumed accessible",
                "Smeargle may Sketch any ordinary Gen III move except Sketch or Struggle; cooperative demonstration access assumed",
                "No move-category, attack-power or quality filter; no event or imported move routes",
            ],
        )

    def valid(self, team):
        if len(team) != 3 or len({m["species"] for m in team}) != 3:
            return False
        key = tuple((m["species"], m.get("level", 50), tuple(m["moves"])) for m in team)
        return self._cached_valid(key)

    def _valid(self, key):
        jobs = []
        for i, (species, level, moves) in enumerate(key):
            if level != 50 or not 1 <= len(moves) <= 4 or len(set(moves)) != len(moves):
                return False
            for move in moves:
                found = self.options.get(species, {}).get(move)
                if not found:
                    return False
                jobs.append((i, found))
        jobs.sort(key=lambda row: len(row[1]))
        chosen = [[] for _ in key]
        used = Counter()

        def assign(at):
            if at == len(jobs):
                return True
            member, options = jobs[at]
            for route in options:
                if route is None:
                    if assign(at + 1):
                        return True
                    continue
                resource = route["resource"]
                scarce = resource["id"] if resource and not resource["repeatable"] else None
                if scarce and used[scarce]:
                    continue
                chosen[member].append(route)
                if not _compatible(chosen[member], 50):
                    chosen[member].pop()
                    continue
                if scarce:
                    used[scarce] += 1
                if assign(at + 1):
                    return True
                if scarce:
                    used[scarce] -= 1
                chosen[member].pop()
            return False

        return assign(0)

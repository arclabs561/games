"""Recombine legal members and optionally change the species or lead."""

from copy import deepcopy

from pokemon.p69_analysis import identity
from pokemon.p69_builds import BLOCKS
from pokemon.p71_builds import Refinement, friendship


class NoCrossError(ValueError):
    pass


def align(a, b):
    names = [m["species"] for m in a["team"]]
    positions = {m["species"]: i for i, m in enumerate(b["team"])}
    unused = iter(i for n, i in positions.items() if n not in names)
    return [positions[n] if n in positions else next(unused) for n in names]


class OpenRefinement(Refinement):
    presets: dict

    def child(self, rng, a, b, seen, *, open_species):
        """Parent indices in returned ancestry refer to the supplied a and b."""
        if not open_species:
            if [m["species"] for m in a["team"]] != [m["species"] for m in b["team"]]:
                raise ValueError("Fixed species parents must share their ordered lineup")
            return self.fresh(rng, [a, b], [0, 1], seen)
        mapping = align(a, b)
        b = dict(b, team=[b["team"][i] for i in mapping], states=[b["states"][i] for i in mapping])
        for _ in range(200):
            team, states, masks = [], [], []
            for j in range(3):
                same = a["team"][j]["species"] == b["team"][j]["species"]
                mask = rng.choices([0, 1], k=4) if same else [rng.randrange(2)] * 4
                mon = deepcopy((a, b)[mask[0]]["team"][j])
                for k, fields in enumerate(BLOCKS):
                    for field in fields:
                        mon[field] = deepcopy((a, b)[mask[k]]["team"][j][field])
                mon["happiness"] = friendship(mon["moves"])
                team.append(mon)
                states.append((a, b)[mask[0]]["states"][j])
                masks.append(mask)
            if len({m["species"] for m in team}) != 3:
                self.rejected["species"] += 1
                continue
            before = identity(team)
            mixed = dict(team=team, states=states)
            draw = rng.randrange(12)
            order = None
            if draw < 4:
                slot = rng.randrange(3)
                choices = sorted(set(self.presets) - {m["species"] for m in team})
                if not choices:
                    self.rejected["species_pool"] += 1
                    continue
                item = team[slot]["item"]
                team[slot] = deepcopy(self.presets[rng.choice(choices)])
                team[slot]["item"] = item
                states[slot] = None
                build = dict(mixed, op="species", slot=slot)
            elif draw == 4:
                slot = rng.choice((1, 2))
                order = list(range(3))
                order[0], order[slot] = order[slot], order[0]
                build = dict(
                    team=[team[j] for j in order],
                    states=[states[j] for j in order],
                    op="lead",
                    slot=slot,
                )
            else:
                build = self.proposal(rng, [mixed], [0])
                if build is None:
                    self.rejected["no_change"] += 1
                    continue
            if {v for j, mask in enumerate(masks) if j != build["slot"] for v in mask} != {0, 1}:
                self.rejected["single_parent"] += 1
                continue
            key = identity(build["team"])
            if key == before:
                self.rejected["no_change"] += 1
                continue
            if key in seen:
                self.rejected["duplicate"] += 1
                continue
            if self.accepted(build["team"]):
                seen.add(key)
                build.update(
                    stats=self.stats(build["team"]),
                    parents=[0, 1],
                    inherited=masks,
                    order=order,
                    second_slots=mapping,
                )
                return build
        raise NoCrossError("Proposal limit exceeded")

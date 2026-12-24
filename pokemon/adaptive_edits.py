"""Experimental heritable proposal weights and step sizes for Tower teams."""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass

from pokemon.p69_analysis import identity
from pokemon.p69_builds import BLOCKS, ITEMS
from pokemon.p71_builds import friendship
from pokemon.p74_builds import NoCrossError, OpenRefinement, align
from pokemon.stat_goals import STATS

KINDS = ("species", "lead", "move", "item", "training", "specimen")


@dataclass(frozen=True)
class Strategy:
    # P74 weights before rejection, expressed with a common denominator of 72.
    weights: tuple[float, ...] = (24, 6, 21, 7, 7, 7)
    ev_step: float = 16
    neighbors: float = 16

    def __post_init__(self):
        if len(self.weights) != len(KINDS) or not all(
            math.isfinite(x) and x > 0 for x in self.weights
        ):
            raise ValueError("Expected six positive finite weights")
        if not 4 <= self.ev_step <= 252 or not 1 <= self.neighbors <= 209:
            raise ValueError("Step size out of bounds")

    def inherit(self, other, rng, sigma=0.2):
        if not math.isfinite(sigma) or not 0 <= sigma <= 1:
            raise ValueError("Invalid adaptation scale")

        def vary(a, b, lo, hi):
            log = (math.log(a) + math.log(b)) / 2 + rng.gauss(0, sigma)
            return math.exp(max(math.log(lo), min(math.log(hi), log)))

        return Strategy(
            tuple(vary(a, b, 0.5, 100) for a, b in zip(self.weights, other.weights, strict=True)),
            min(252, max(4, vary(self.ev_step, other.ev_step, 4, 252))),
            min(209, max(1, vary(self.neighbors, other.neighbors, 1, 209))),
        )


def transfer(evs, step, rng):
    pairs = [(a, b) for a in STATS for b in STATS if a != b and evs[a] >= 4 and evs[b] <= 251]
    if not pairs:
        return None
    a, b = rng.choice(pairs)
    n = 4 * min(round(step / 4), evs[a] // 4, (255 - evs[b]) // 4)
    return dict(evs, **{a: evs[a] - n, b: evs[b] + n})


class AdaptiveRefinement(OpenRefinement):
    def nearby(self, name, occupied, count):
        base = self.info[name]["base"]

        def distance(other):
            return sum((base[k] - self.info[other]["base"][k]) ** 2 for k in STATS)

        return sorted(set(self.presets) - occupied, key=lambda n: (distance(n), n))[: round(count)]

    def child(self, rng, a, b, seen, *, open_species, mode="inherit"):
        left, right = (Strategy(**p.get("strategy", {})) for p in (a, b))
        if mode not in ("fixed", "redraw", "inherit"):
            raise ValueError("Unknown strategy mode")
        if mode != "inherit":
            left = right = Strategy()
        strategy = left.inherit(right, rng)
        if mode == "fixed":
            strategy = Strategy()
        mapping = align(a, b)
        weights = list(strategy.weights)
        if not open_species:
            if [m["species"] for m in a["team"]] != [m["species"] for m in b["team"]]:
                raise ValueError("Expected identical ordered trios")
            weights[:2] = [0, 0]
        for attempt in range(200):
            kind = rng.choices(KINDS, weights)[0]
            slot = rng.choice((1, 2)) if kind == "lead" else rng.randrange(3)
            team, states, masks = [], [], []
            for j, k in enumerate(mapping):
                x, y = a["team"][j], b["team"][k]
                mask = (
                    rng.choices([0, 1], k=4)
                    if x["species"] == y["species"]
                    else [rng.randrange(2)] * 4
                )
                mon = deepcopy((x, y)[mask[0]])
                for donor, fields in zip(mask, BLOCKS, strict=True):
                    for field in fields:
                        mon[field] = deepcopy((x, y)[donor][field])
                mon["happiness"] = friendship(mon["moves"])
                team.append(mon)
                states.append((a["states"][j], b["states"][k])[mask[0]])
                masks.append(mask)
            if {v for j, m in enumerate(masks) if j != slot for v in m} != {0, 1}:
                continue
            before = identity(team)
            old_stats = self.stats(team) if kind == "training" else None
            m = team[slot]
            order = None
            if kind == "species":
                choices = self.nearby(
                    m["species"], {v["species"] for v in team}, strategy.neighbors
                )
                if not choices:
                    continue
                team[slot] = dict(deepcopy(self.presets[rng.choice(choices)]), item=m["item"])
                states[slot] = None
            elif kind == "lead":
                order = list(range(3))
                order[0], order[slot] = slot, 0
                team = [team[j] for j in order]
                states = [states[j] for j in order]
            elif kind == "training":
                evs = transfer(m["evs"], strategy.ev_step, rng)
                if not evs:
                    continue
                m["evs"] = evs
            elif kind == "move":
                choices = [v for v in self.pool.moves[m["species"]] if v not in m["moves"]]
                if not choices:
                    continue
                if len(m["moves"]) < 4:
                    m["moves"].append(rng.choice(choices))
                else:
                    m["moves"][rng.randrange(4)] = rng.choice(choices)
                m["happiness"] = friendship(m["moves"])
            elif kind == "item":
                m["item"] = rng.choice(ITEMS)
            else:
                specimen, states[slot] = self.specimen(rng, m["species"])
                m.update(specimen)
            key = identity(team)
            if key == before or key in seen or not self.accepted(team):
                continue
            stats = self.stats(team)
            if stats == old_stats:
                continue
            seen.add(key)
            return dict(
                team=team,
                states=states,
                stats=stats,
                parents=[0, 1],
                slot=slot,
                op=kind,
                order=order,
                second_slots=mapping,
                inherited=masks,
                strategy=asdict(strategy),
                attempts=attempt + 1,
            )
        raise NoCrossError("Adaptive proposal limit")

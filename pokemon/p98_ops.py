"""P98 proposals across species, specimen, moves, items, training and order.

Weights describe proposals before legality and duplicate rejection. They are
heuristics to test on fresh battles. No battle score is consulted here.
"""

import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from pokemon.emerald_pool import name
from pokemon.move_metadata import metadata
from pokemon.p69_analysis import identity
from pokemon.p69_builds import BLOCKS, ITEMS, training
from pokemon.p69_pool import display
from pokemon.p71_builds import friendship
from pokemon.p74_builds import NoCrossError, align
from pokemon.p76_analysis import contributions
from pokemon.stat_goals import STATS
from pokemon.tower_catalog import clean

OPERATIONS = (
    ("crossover", 15),
    ("species", 15),
    ("move", 25),
    ("moveset", 10),
    ("item", 10),
    ("ev_local", 10),
    ("training", 5),
    ("specimen", 5),
    ("lead", 5),
)


@lru_cache(maxsize=2)
def facts(root):
    """Read the pinned game's move categories and species types once."""
    root = Path(root)
    moves = {display(token): row for token, row in metadata(root).items()}
    types = {}
    for token, body in re.findall(
        r"\[SPECIES_(\w+)\]\s*=\s*\{(.*?)\n\s*\}",
        clean(root / "src/data/pokemon/species_info.h"),
        re.S,
    ):
        match = re.search(r"\.types\s*=\s*\{([^}]+)\}", body)
        if match:
            types[name(token)] = tuple(v.title() for v in re.findall(r"TYPE_(\w+)", match[1]))
    return moves, types


def configure(sampler, root):
    """Attach proposal metadata after preparing the sampler's legal catalog."""
    sampler.p98_moves, sampler.p98_types = facts(str(Path(root).resolve()))
    if set(sampler.presets) - sampler.p98_types.keys():
        raise ValueError("Missing species types")
    if any(set(v) - sampler.p98_moves.keys() for v in sampler.pool.moves.values()):
        raise ValueError("Missing move metadata")


def move_weights(sampler, mon, options):
    """A proposal preference, with support for every available move."""
    stats = sampler.stats([mon])[0]
    result = []
    for move in options:
        data = sampler.p98_moves[move]
        if data["category"] == "Status" or data["power_kind"] != "fixed_base":
            result.append(40.0)
            continue
        attack = stats["atk" if data["category"] == "Physical" else "spa"]
        stab = 1.5 if data["type"] in sampler.p98_types[mon["species"]] else 1
        accuracy = (data["accuracy"] or 100) / 100
        result.append(1 + data["power"] * accuracy * stab * attack / 100)
    return result


def moves(sampler, rng, mon, count, *, exclude=()):
    """Half uniform, half weighted, sampling without duplicate move slots."""
    options = sorted(set(sampler.pool.moves[mon["species"]]) - set(exclude))
    guided = rng.random() < 0.5
    weights = move_weights(sampler, mon, options) if guided else [1.0] * len(options)
    chosen = []
    for _ in range(min(count, len(options))):
        i = rng.choices(range(len(options)), weights=weights)[0]
        chosen.append(options.pop(i))
        weights.pop(i)
    return chosen


def local_training(rng, evs):
    """Move points or spend spare capacity, including nonmultiples of four."""
    remaining = 510 - sum(evs.values())
    choices = [
        (source, target)
        for source in [None, *STATS]
        for target in STATS
        if source != target
        and evs[target] < 255
        and (remaining > 0 if source is None else evs[source] > 0)
    ]
    source, target = rng.choice(choices)
    amount = rng.randint(
        1, min(32, 255 - evs[target], remaining if source is None else evs[source])
    )
    result = evs.copy()
    result[target] += amount
    if source is not None:
        result[source] -= amount
    return result


def recombine(rng, a, b, mapping, copy_first):
    team, states, masks = [], [], []
    for j, other in enumerate(mapping):
        members = a["team"][j], b["team"][other]
        same = members[0]["species"] == members[1]["species"]
        mask = (
            [0] * 4 if copy_first else rng.choices((0, 1), k=4) if same else [rng.randrange(2)] * 4
        )
        mon = deepcopy(members[mask[0]])
        for i, fields in enumerate(BLOCKS):
            for field in fields:
                mon[field] = deepcopy(members[mask[i]][field])
        mon["happiness"] = friendship(mon["moves"])
        team.append(mon)
        states.append((a["states"][j], b["states"][other])[mask[0]])
        masks.append(mask)
    return team, states, masks


def child(sampler, rng, a, b, seen, *, key_for=identity, donors=contributions):
    """Return one new legal build, preserving both inputs and recording provenance."""
    mapping = align(a, b)
    for attempt in range(400):
        op = rng.choices([k for k, _ in OPERATIONS], weights=[w for _, w in OPERATIONS])[0]
        copy_first = op != "crossover" and rng.random() < 0.2
        team, states, masks = recombine(rng, a, b, mapping, copy_first)
        if len({m["species"] for m in team}) != 3:
            sampler.rejected["p98_species"] += 1
            continue
        slot = None if op == "crossover" else rng.randrange(3)
        order = None
        if slot is not None:
            mon = team[slot]
            if op == "species":
                choices = sorted(set(sampler.presets) - {m["species"] for m in team})
                if not choices:
                    sampler.rejected["p98_species_pool"] += 1
                    continue
                mon, states[slot] = sampler.member(rng, rng.choice(choices))
                mon["item"] = team[slot]["item"]
                mon["moves"] = moves(sampler, rng, mon, 4)
                team[slot] = mon
            elif op == "move":
                replacement = moves(sampler, rng, mon, 1, exclude=mon["moves"])
                if not replacement:
                    sampler.rejected["p98_move_pool"] += 1
                    continue
                if len(mon["moves"]) < 4:
                    mon["moves"].extend(replacement)
                else:
                    mon["moves"][rng.randrange(4)] = replacement[0]
            elif op == "moveset":
                mon["moves"] = moves(sampler, rng, mon, 4)
            elif op == "item":
                occupied = {m["item"] for j, m in enumerate(team) if j != slot and m["item"]}
                options = [i for i in ITEMS if i not in occupied and i != mon["item"]]
                mon["item"] = rng.choice(options)
            elif op == "ev_local":
                mon["evs"] = local_training(rng, mon["evs"])
            elif op == "training":
                mon["evs"] = training(rng)
            elif op == "specimen":
                specimen, states[slot] = sampler.specimen(rng, mon["species"])
                mon.update(specimen)
            elif op == "lead":
                slot = rng.choice((1, 2))
                order = list(range(3))
                order[0], order[slot] = order[slot], order[0]
                team = [team[j] for j in order]
                states = [states[j] for j in order]
        for mon in team:
            mon["happiness"] = friendship(mon["moves"])
        shuffled = None
        if rng.random() < 0.1:
            shuffled = rng.randrange(3)
            rng.shuffle(team[shuffled]["moves"])
        candidate = dict(
            team=team,
            states=states,
            op=op,
            slot=slot,
            inherited=masks,
            second_slots=mapping,
            order=order,
            parents=[0, 1],
            copied_first=copy_first,
            shuffled_moves=shuffled,
            proposal_attempts=attempt + 1,
        )
        if op == "crossover" and donors(candidate, [a, b]) != [0, 1]:
            sampler.rejected["p98_single_source"] += 1
            continue
        key = key_for(team)
        if key in seen or key in (key_for(a["team"]), key_for(b["team"])):
            sampler.rejected["p98_duplicate"] += 1
            continue
        if sampler.accepted(team):
            candidate["stats"] = sampler.stats(team)
            seen.add(key)
            return candidate
    raise NoCrossError("P98 proposal limit exceeded")

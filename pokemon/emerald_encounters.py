"""Forward Emerald land creation, conditional on an encounter already triggering.

The state is immediately before ChooseWildMonIndex_Land. No lead effects,
repel, Safari, outbreaks, battle facilities, or intervening RNG calls are modeled.
Uniform uint32 starting states are a reproducible prior over RNG phase, not an
empirical model of players or elapsed time. The LCG has a full uint32 period.
Source: pinned pret wild_encounter.c, pokemon.c, random.c and random.h.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from pokemon.dome import revision
from pokemon.emerald_pool import PRET_COMMIT

NATURES = "Hardy Lonely Brave Adamant Naughty Bold Docile Relaxed Impish Lax Timid Hasty Serious Jolly Naive Modest Mild Quiet Bashful Rash Calm Gentle Sassy Careful Quirky".split()


@lru_cache(maxsize=8)
def _data(root):
    root = Path(root)
    if revision(root) != PRET_COMMIT:
        raise ValueError("Wrong Emerald source")
    groups = json.loads((root / "src/data/wild_encounters.json").read_text())[
        "wild_encounter_groups"
    ]
    group = next(g for g in groups if g["label"] == "gWildMonHeaders")
    rates = next(f["encounter_rates"] for f in group["fields"] if f["type"] == "land_mons")
    maps = {
        e["map"]: e["land_mons"]["mons"]
        for e in group["encounters"]
        if "land_mons" in e and not any(x in e["map"] for x in ("SAFARI", "BATTLE_"))
    }
    info = (root / "src/data/pokemon/species_info.h").read_text()
    species = {}
    for name, body in re.findall(r"\[SPECIES_(\w+)\]\s*=\s*\{(.*?)\n\s*\}", info, re.S):
        gender = re.search(r"\.genderRatio\s*=\s*([^,]+)", body)
        abilities = re.search(r"\.abilities\s*=\s*\{\s*ABILITY_(\w+),\s*ABILITY_(\w+)", body)
        if gender and abilities:
            value = gender[1].strip()
            ratio = {"MON_MALE": 0, "MON_FEMALE": 254, "MON_GENDERLESS": 255}.get(value)
            if ratio is None:
                ratio = min(254, int(float(re.search(r"[\d.]+", value)[0]) * 255 / 100))
            species[name] = (ratio, abilities.groups())
    return maps, rates, species


def tables(root):
    """Return map-token to twelve source land slots (defensive JSON copy)."""
    return json.loads(json.dumps(_data(str(root))[0]))


class _Rng:
    def __init__(self, state):
        if not isinstance(state, int) or not 0 <= state <= 0xFFFFFFFF:
            raise ValueError("state must be uint32")
        self.state = state
        self.trace = []

    def draw(self, purpose):
        self.state = (1103515245 * self.state + 24691) & 0xFFFFFFFF
        value = self.state >> 16
        self.trace.append({"purpose": purpose, "state": self.state, "value": value})
        return value

    def pid(self):
        return self.draw("pid_low") | (self.draw("pid_high") << 16)


def _finish(species_info, species, level, pid, rng, state):
    a, b = rng.draw("ivs_hp_atk_def"), rng.draw("ivs_spe_spa_spd")
    ratio, abilities = species_info[species]
    gender = "N" if ratio == 255 else ("F" if ratio == 254 or (pid & 255) < ratio else "M")
    ability_slot = (pid & 1) if abilities[1] != "NONE" else 0
    return dict(
        species=species,
        level=level,
        gender=gender,
        ability=abilities[ability_slot],
        ability_slot=ability_slot,
        nature=NATURES[pid % 25],
        pid=pid,
        ivs=dict(
            hp=a & 31,
            atk=(a >> 5) & 31,
            **{"def": (a >> 10) & 31},
            spe=b & 31,
            spa=(b >> 5) & 31,
            spd=(b >> 10) & 31,
        ),
        initial_state=state,
        final_state=rng.state,
        trace=rng.trace,
    )


def roll(root, location, state):
    """Generate an uninterrupted Method H1 ordinary land encounter."""
    maps, rates, species_info = _data(str(root))
    slots = maps[location]
    rng = _Rng(state)
    ticket = rng.draw("slot") % sum(rates)
    slot = 0
    while ticket >= rates[slot]:
        ticket -= rates[slot]
        slot += 1
    entry = slots[slot]
    low, high = sorted((entry["min_level"], entry["max_level"]))
    level = low + rng.draw("level") % (high - low + 1)
    nature = rng.draw("nature") % 25
    pid = rng.pid()
    while pid % 25 != nature:
        pid = rng.pid()
    result = _finish(
        species_info, entry["species"].removeprefix("SPECIES_"), level, pid, rng, state
    )
    result.update(location=location, slot=slot, method="H1")
    return result

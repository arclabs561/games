"""Source-checked level-50 build routes for Emerald's two native pseudo-legendaries.

The default resource budget permits one copy of each scarce TM. Earthquake can
be replenished by high-level Pickup or Trainer Hill; callers may supply extra
copies explicitly. Game Corner Flamethrower costs 4,000 coins per specimen.
These routes require retained moves and gifts, and omit breeding and tutors.
"""

import re
from collections import Counter
from pathlib import Path

from pokemon.dome import revision
from pokemon.emerald_pool import PRET_COMMIT
from pokemon.tower_catalog import clean

MACHINES = {
    "Earthquake": "TM26",
    "Shadow Ball": "TM30",
    "Brick Break": "TM31",
    "Aerial Ace": "TM40",
    "Flamethrower": None,
    "Protect": None,
    "Strength": None,
    "Fly": None,
}


def token(move):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", move.replace(" ", "")).upper()


def options(root, species):
    """Return audited alternatives; unsupported species raise rather than guess."""
    root = Path(root)
    if revision(root) != PRET_COMMIT:
        raise ValueError("Wrong Emerald source")
    if species not in ("Bagon", "Shelgon", "Salamence", "Metang", "Metagross"):
        raise ValueError("No audited build routes for species")
    dragon = species in ("Bagon", "Shelgon", "Salamence")
    ancestor = "Bagon" if dragon else "Metang"
    route = (
        "Catch Bagon in Meteor Falls. Keep Bagon through level 49 for Dragon Claw "
        "and Crunch; evolve to Shelgon at 49, then Salamence at 50. Retain moves."
        if dragon
        else "Retain Steven's Beldum gift. Evolve at 20; delay Metang's "
        "evolution until learning Meteor Mash at 50, then evolve immediately."
    )
    if species == "Bagon":
        route = "Keep Bagon unevolved through level 50, retaining Crunch and Dragon Claw."
    if species == "Shelgon":
        route = "Keep Bagon until 49 for Dragon Claw and Crunch; evolve at 49 and retain moves."
    if species == "Metang":
        route = "Keep Metang unevolved at level 50 after learning Meteor Mash."
    sets = (
        [
            ["Dragon Claw", "Crunch", "Flamethrower", "Strength"],
            ["Dragon Claw", "Earthquake", "Flamethrower", "Aerial Ace"],
            ["Dragon Claw", "Brick Break", "Flamethrower", "Protect"],
        ]
        if dragon
        else [
            ["Meteor Mash", "Earthquake", "Shadow Ball", "Protect"],
            ["Meteor Mash", "Brick Break", "Psychic", "Strength"],
            ["Meteor Mash", "Psychic", "Strength", "Protect"],
        ]
    )
    if species in ("Bagon", "Shelgon"):
        sets = [
            ["Dragon Claw", "Crunch", "Flamethrower", "Strength"],
            ["Dragon Claw", "Crunch", "Flamethrower", "Protect"],
            ["Dragon Claw", "Headbutt", "Flamethrower", "Protect"],
        ]
    if species == "Salamence":
        sets.append(["Fly", "Earthquake", "Flamethrower", "Dragon Claw"])
    levels = clean(root / "src/data/pokemon/level_up_learnsets.h")
    table = levels.split(f"s{ancestor}LevelUpLearnset[] = {{", 1)[1].split("};", 1)[0]
    natural = {
        m
        for level, m in re.findall(r"LEVEL_UP_MOVE\(\s*(\d+), MOVE_(\w+)\)", table)
        if int(level) <= 50
    }
    machines = clean(root / "src/data/pokemon/tmhm_learnsets.h")
    machine = machines.split(f"[SPECIES_{species.upper()}]", 1)[1].split("} }", 1)[0]
    result = []
    for moves in sets:
        cost = []
        for move in moves:
            t = token(move)
            if t in natural:
                continue
            if move not in MACHINES or f".{t} = TRUE" not in machine:
                raise ValueError(f"Unsupported source for {species} {move}")
            if MACHINES[move]:
                cost.append(MACHINES[move])
        result.append(
            dict(moves=moves, cost=cost, route=route + " Buy repeatable machines as needed.")
        )
    return result


def validate(team_options, copies=None):
    """Reject scarce TM demand beyond supplied acquisition inventory."""
    limits = Counter({v: 1 for v in MACHINES.values() if v})
    if copies is not None:
        if any(k not in limits or type(v) is not int or v < 0 for k, v in copies.items()):
            raise ValueError("Invalid TM inventory")
        limits.update({k: v - limits[k] for k, v in copies.items()})
    used = Counter()
    for build in team_options:
        if len(build["moves"]) != 4 or len(set(build["moves"])) != 4:
            raise ValueError("Expected four distinct moves")
        used.update(build["cost"])
    if any(n > limits[k] for k, n in used.items()):
        raise ValueError("Insufficient scarce TM copies")

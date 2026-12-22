"""Entry and species-route checks for the recorded solo Emerald save.

Uses the pinned reachability catalog with Mudkip, Latios and Delcatty.
This checks species access, level, clauses and stat bounds. Moves, ability,
nature, held-item acquisition and joint resource costs need their own checks.
Emerald's level-50 mode accepts lower levels without scaling them.
"""

import json
from functools import lru_cache
from pathlib import Path

from pokemon.emerald_pool import BANNED, PRET_COMMIT
from pokemon.stat_goals import STATS


@lru_cache(maxsize=1)
def routes():
    data = json.loads((Path(__file__).parent / "results/width.json").read_bytes())
    if data["source"] != PRET_COMMIT:
        raise ValueError("Unexpected route source")
    result = data["routes"]
    # The battle catalog raises these to seven to retain Wurmple attacks.
    # Entry eligibility also permits their level-five wild encounters.
    for species in ("Silcoon", "Cascoon"):
        result[species] = dict(result[species], minimum_level=5)
    return result


def validate(team):
    """Reject entry-rule violations and species outside the declared save.

    Empty held items can repeat. There is no separate Tower banned-item list
    in frontier_util.c AppendIfValid. A valid entry does not certify that
    an item was acquired, that a moveset is legal, or that its ability exists.
    """
    if not isinstance(team, (list, tuple)) or len(team) != 3:
        raise ValueError("Tower singles requires three members")
    species, items = set(), set()
    for mon in team:
        if not isinstance(mon, dict):
            raise ValueError("Expected a Pokémon set")
        name = mon.get("species")
        if name in BANNED or name in ("Egg", "MissingNo.") or mon.get("isEgg"):
            raise ValueError("Banned species or egg")
        if name not in routes():
            raise ValueError(f"{name} is unavailable in this solo save")
        if name in species:
            raise ValueError("Duplicate species")
        species.add(name)
        level = mon.get("level")
        if type(level) is not int or not routes()[name]["minimum_level"] <= level <= 50:
            raise ValueError("Level outside reachable level-50 entry range")
        item = mon.get("item", "")
        if not isinstance(item, str):
            raise ValueError("Invalid held item")
        key = "".join(c for c in item.lower() if c.isalnum())
        if key:
            if key in items:
                raise ValueError("Duplicate held item")
            items.add(key)
        for field, ceiling in (("ivs", 31), ("evs", 255)):
            values = mon.get(field)
            if not isinstance(values, dict) or set(values) != set(STATS):
                raise ValueError(f"Expected six {field}")
            if any(type(n) is not int or not 0 <= n <= ceiling for n in values.values()):
                raise ValueError(f"Invalid {field}")
        if sum(mon["evs"].values()) > 510:
            raise ValueError("EV total exceeds 510")

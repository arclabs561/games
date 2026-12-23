"""Playable Pike room proxy with persistent damage and explicit fidelity limits."""

import re
from copy import deepcopy
from pathlib import Path

from pokemon.dome import revision
from pokemon.emerald_pool import PRET_COMMIT, name
from pokemon.emerald_streak import Streak

ROOMS = ("single", "heal_full", "npc", "status", "heal_part", "wild", "hard", "double")
HINTS = (
    "people",
    "people",
    "whispering",
    "nostalgia",
    "nostalgia",
    "pokemon",
    "pokemon",
    "whispering",
)
LIMITS = [
    "First fourteen rooms only; Lucy and later challenges are not modeled.",
    "Battle opponents use the ordinary Tower bank; Pike trainer and wild tables are not used.",
    "Wild rooms force one battle; walking encounters, fleeing and overworld poison are omitted.",
    "Status targeting uses uniform shuffling and skips immune targets without cartridge redraws.",
    "Double rooms use singles battle proxies.",
    "The fixed route always takes the hinted door; no hint strategy is optimized.",
    "Independent Python random draws replace cartridge RNG correlations.",
]


def heal(mon):
    if "maxhp" in mon:
        mon["hp"] = mon["maxhp"]
    mon.pop("status", None)
    mon.pop("sleepTurns", None)
    mon.pop("pp", None)  # Omission requests fresh base PP from the battle adapter.


def alive(mon):
    return mon.get("hp", 1) > 0


def room(rng, party):
    """Choose the hinted room as in SetHintedRoom with healing enabled."""
    door = rng.randrange(3)
    index = rng.randrange(8)
    if index == 3 and not any(alive(m) and not m.get("status") for m in party):
        index = 2
    if index == 7 and sum(map(alive, party)) < 2:
        index = 2
    return door, index


def species_types(root):
    text = (root / "src/data/pokemon/species_info.h").read_text()
    return {
        name(species): re.findall(r"TYPE_(\w+)", body)
        for species, body in re.findall(
            r"\[SPECIES_(\w+)\]\s*=\s*\{.*?\.types\s*=\s*\{([^}]+)", text, re.S
        )
    }


def eligible(mon, status, types):
    """Pike DoesTypePreventStatus and DoesAbilityPreventStatus rules."""
    blocked_types = {
        "tox": {"STEEL", "POISON"},
        "frz": {"ICE"},
        "par": {"GROUND", "ELECTRIC"},
        "brn": {"FIRE"},
        "slp": set(),
    }
    blocked_abilities = {
        "tox": {"immunity"},
        "frz": {"magmaarmor"},
        "par": {"limber"},
        "brn": {"waterveil"},
        "slp": {"insomnia", "vitalspirit"},
    }
    ability = re.sub(r"[^a-z]", "", mon.get("ability", "").lower())
    return (
        alive(mon)
        and not mon.get("status")
        and not blocked_types[status].intersection(types[mon["species"]])
        and ability not in blocked_abilities[status]
    )


def run(root, team, rng, battle):
    root = Path(root)
    if revision(root) != PRET_COMMIT:
        raise ValueError("Wrong Emerald source")
    if len(team) != 3:
        raise ValueError("Pike requires three Pokemon")
    source = (root / "include/constants/battle_pike.h").read_text()
    if "#define NUM_PIKE_ROOMS 14" not in source:
        raise ValueError("Pike room count changed")
    types = species_types(root)
    tower = Streak(root)
    party = deepcopy(team)
    events: list[dict] = []
    battles = 0
    for number in range(1, 15):
        door, index = room(rng, party)
        event = dict(room=number, door=door, hint=HINTS[index], kind=ROOMS[index])
        if index in (1, 4):
            indices = list(range(3))
            rng.shuffle(indices)
            count = 3 if index == 1 else rng.randrange(1, 3)
            for i in indices[:count]:
                heal(party[i])
            event["healed"] = indices[:count]
        elif index == 3:
            roll = rng.randrange(100)
            status = (
                "tox"
                if roll < 35
                else "frz"
                if roll < 60
                else "par"
                if roll < 80
                else "slp"
                if roll < 90
                else "brn"
            )
            indices = [i for i, m in enumerate(party) if alive(m) and not m.get("status")]
            rng.shuffle(indices)
            indices = indices[: 1 if number <= 4 else 2 if number <= 9 else 3]
            indices = [i for i in indices if eligible(party[i], status, types)]
            for i in indices:
                party[i]["status"] = status
                party[i].pop("sleepTurns", None)
            event.update(status=status, affected=indices)
        elif index in (0, 5, 6, 7):
            trainer, rival = tower.draw(rng)
            if index == 5:
                rival = rival[:1]
            result = battle(deepcopy(party), rival, trainer=trainer, mode="singles")
            battles += 1
            if "party" not in result or len(result["party"]) != 3:
                raise ValueError("Battle callback must return all three persistent party states")
            party = deepcopy(result["party"])
            event["battle"] = result
            event["battle_mode"] = "singles"
            if result["capped"] or result["winner"] != "p1":
                events.append(event)
                break
            if index == 6:
                for mon in party:
                    heal(mon)
                event["healed"] = [0, 1, 2]
        events.append(event)
    return dict(
        facility="pike",
        fidelity="proxy",
        completed=len(events) == 14
        and events[-1].get("battle", {}).get("winner", "p1") == "p1"
        and not events[-1].get("battle", {}).get("capped", False),
        rooms=len(events),
        battles=battles,
        party=party,
        events=events,
        limitations=LIMITS,
    )

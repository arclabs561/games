"""Species reachability for one postgame Emerald save with Mudkip and Latios.

Requires the pinned pret checkout, a working clock, retained gifts and access to
both fossils after the League. No link trades, events or altered encounter tables.
This is a reachability catalog, not a jointly affordable roster or a set validator.
Stone, berry, breeding and training costs remain obligations of acquisition plans.
"""

import json
import re
import subprocess
from pathlib import Path

PRET_COMMIT = "6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516"
EXCLUSIONS = (
    "Non-map Frontier encounters cannot be captured",
    "Unused maps and alternate Altering Cave distributions",
    "Link trade evolutions, event islands, other starters and Latias",
    "Johto starter gift requires unavailable Hoenn species without trades",
    "Frontier banned species and encounters above the requested level",
)
BANNED = {
    "Mewtwo",
    "Mew",
    "Lugia",
    "Ho-Oh",
    "Celebi",
    "Kyogre",
    "Groudon",
    "Rayquaza",
    "Jirachi",
    "Deoxys",
}


def name(token):
    """Translate source constants into species display names."""
    text = token.removeprefix("SPECIES_")
    return {
        "MR_MIME": "Mr. Mime",
        "HO_OH": "Ho-Oh",
        "NIDORAN_F": "Nidoran-F",
        "NIDORAN_M": "Nidoran-M",
        "FARFETCHD": "Farfetch'd",
    }.get(text, text.title().replace("_", "-"))


def pool(root: Path, level=50, *, moon="Delcatty"):
    """Return reachable species with source, route, minimum level and conditions."""
    root = Path(root)
    if not 5 <= level <= 100:
        raise ValueError("level must be between 5 and 100")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if revision != PRET_COMMIT:
        raise ValueError("Unexpected pret revision")
    if moon not in ("Delcatty", "Wigglytuff"):
        raise ValueError("Choose a single Moon Stone evolution")
    unavailable = {"Delcatty", "Wigglytuff"} - {moon}
    result = {}

    def add(species, minimum, source, route, conditions=()):
        if minimum > level or species in BANNED or species in unavailable:
            return False
        if species in result and result[species]["minimum_level"] <= minimum:
            return False
        result[species] = dict(
            source=source,
            evolution_route=route,
            level=level,
            minimum_level=minimum,
            conditions=list(conditions),
            source_revision=revision,
        )
        return True

    data = json.loads((root / "src/data/wild_encounters.json").read_text())
    for group in data["wild_encounter_groups"]:
        if not group.get("for_maps"):
            continue
        for entry in group["encounters"]:
            location = entry["map"]
            if "UNUSED" in location or location == "MAP_ALTERING_CAVE":
                continue
            for method, table in entry.items():
                if not isinstance(table, dict) or "mons" not in table:
                    continue
                for slot in table["mons"]:
                    species = name(slot["species"])
                    conditions = ["working clock and low tide"] if "LOW_TIDE" in location else []
                    add(
                        species,
                        slot["min_level"],
                        f"wild_encounters.json/{location}/{method}",
                        [species],
                        conditions,
                    )
    # Default Altering Cave contains Zubat, already available elsewhere.
    gifts = {
        "Mudkip": (5, "src/starter_choose.c", "chosen starter"),
        "Latios": (40, "src/roamer.c", "choose blue roaming encounter"),
        "Beldum": (5, "data/maps/MossdeepCity_StevensHouse/scripts.inc", "postgame gift"),
        "Castform": (
            25,
            "data/maps/Route119_WeatherInstitute_2F/scripts.inc",
            "Weather Institute gift",
        ),
        "Wynaut": (5, "data/maps/LavaridgeTown/scripts.inc", "hatch gift egg"),
        "Lileep": (
            20,
            "data/maps/RustboroCity_DevonCorp_2F/scripts.inc",
            "revive fossil; both available postgame",
        ),
        "Anorith": (
            20,
            "data/maps/RustboroCity_DevonCorp_2F/scripts.inc",
            "revive fossil; both available postgame",
        ),
        "Feebas": (20, "src/wild_encounter.c", "find Route119 fishing tiles"),
        "Sudowoodo": (40, "data/maps/BattleFrontier_OutsideEast/scripts.inc", "use Wailmer Pail"),
        "Regirock": (
            40,
            "data/maps/DesertRuins/scripts.inc",
            "solve chamber puzzles with Wailord and Relicanth",
        ),
        "Regice": (
            40,
            "data/maps/IslandCave/scripts.inc",
            "solve chamber puzzles with Wailord and Relicanth",
        ),
        "Registeel": (
            40,
            "data/maps/AncientTomb/scripts.inc",
            "solve chamber puzzles with Wailord and Relicanth",
        ),
    }
    for species, (minimum, source, condition) in gifts.items():
        add(species, minimum, source, [species], [condition])
    if "Skitty" in result and "Ditto" in result:
        add(
            "Meowth",
            5,
            "data/maps/BattleFrontier_Lounge6/scripts.inc",
            ["Meowth"],
            ["Give Skitty to the NPC for Meowth, then breed with Ditto for independent specimens"],
        )
    for baby, parent, condition in [
        ("Pichu", "Pikachu", "breed with Ditto"),
        ("Igglybuff", "Jigglypuff", "breed with Ditto"),
        ("Azurill", "Marill", "breed with Sea Incense and Ditto"),
    ]:
        if parent in result and "Ditto" in result:
            add(baby, 5, "src/daycare.c", [parent, baby], [condition])
    source = (root / "src/data/pokemon/evolution.h").read_text()
    edges = []
    for parent, block in re.findall(r"\[(SPECIES_\w+)\]\s*=\s*\{(.*?)\}\},", source, re.S):
        for method, parameter, child in re.findall(
            r"\{(EVO_\w+),\s*(\w+),\s*(SPECIES_\w+)\}", block + "}"
        ):
            if "TRADE" not in method:
                edges.append((name(parent), method, parameter, name(child)))
    changed = True
    while changed:
        changed = False
        for parent, method, parameter, child in edges:
            if parent not in result:
                continue
            previous = result[parent]
            minimum = previous["minimum_level"]
            if method == "EVO_ITEM":
                required = minimum
            elif parameter.isdigit() and method not in {
                "EVO_BEAUTY",
                "EVO_FRIENDSHIP",
                "EVO_FRIENDSHIP_DAY",
                "EVO_FRIENDSHIP_NIGHT",
            }:
                required = max(minimum + 1, int(parameter))
            else:
                required = minimum + 1
            condition = f"{method} {parameter}"
            if "SHEDINJA" in method:
                condition += "; spare party slot and Poké Ball"
            changed |= add(
                child,
                required,
                "src/data/pokemon/evolution.h",
                previous["evolution_route"] + [child],
                previous["conditions"] + [condition],
            )
    return dict(sorted(result.items()))

"""Read Emerald acquisition tables from a pret/pokeemerald checkout.

Entries describe source compatibility, not simultaneous moveset legality or
availability without trades. Egg moves belong to the hatchling species.
"""

import re
from pathlib import Path


def _text(path: Path) -> str:
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)


def _entries(text: str) -> dict[str, str]:
    matches = list(re.finditer(r"\[SPECIES_(\w+)\]\s*=", text))
    return {
        match[1]: text[match.end() : matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        for i, match in enumerate(matches)
    }


def load(root: Path) -> dict[str, dict]:
    """Load all 386 national species, retaining raw evolution conditions.

    Keys use C constant spelling without SPECIES_/MOVE_. Evolution methods
    retain EVO_ and item parameters retain ITEM_. Gender is the source C
    expression; egg_groups omit EGG_GROUP_. Lists preserve source order.
    """
    base = root / "src/data/pokemon"
    dex = _text(root / "include/constants/pokedex.h")
    names = re.findall(r"^\s*NATIONAL_DEX_(\w+)\s*[,=]", dex, re.M)
    names = names[names.index("BULBASAUR") : names.index("DEOXYS") + 1]
    if len(names) != 386 or len(set(names)) != 386:
        raise ValueError("Expected the 386 Emerald national species")
    learnsets = {
        name: [
            [int(level), move]
            for level, move in re.findall(r"LEVEL_UP_MOVE\(\s*(\d+),\s*MOVE_(\w+)\)", body)
        ]
        for name, body in re.findall(
            r"(s\w+LevelUpLearnset)\[\]\s*=\s*\{(.*?)\};",
            _text(base / "level_up_learnsets.h"),
            re.S,
        )
    }
    pointers = dict(
        re.findall(
            r"\[SPECIES_(\w+)\]\s*=\s*(s\w+LevelUpLearnset)",
            _text(base / "level_up_learnset_pointers.h"),
        )
    )
    machines = _entries(_text(base / "tmhm_learnsets.h"))
    tutors = _entries(_text(base / "tutor_learnsets.h"))
    info = _entries(_text(base / "species_info.h"))
    evolutions = _entries(_text(base / "evolution.h"))
    eggs = {
        name: re.findall(r"MOVE_(\w+)", body)
        for name, body in re.findall(
            r"egg_moves\(([A-Z_0-9]+),(.+?)\)",
            _text(base / "egg_moves.h"),
            re.S,
        )
    }
    result = {}
    for name in names:
        body = info[name]
        groups = re.search(r"\.eggGroups\s*=\s*\{([^}]+)", body)
        gender = re.search(r"\.genderRatio\s*=\s*([^,]+)", body)
        if groups is None or gender is None:
            raise ValueError(f"Missing breeding metadata for {name}")
        result[name] = {
            "levels": learnsets[pointers[name]],
            "machines": re.findall(r"\.(\w+)\s*=\s*TRUE", machines[name]),
            "tutors": re.findall(r"TUTOR\(MOVE_(\w+)\)", tutors[name]),
            "eggs": eggs.get(name, []),
            "evolves": [
                list(match)
                for match in re.findall(
                    r"\{(EVO_\w+),\s*([^,{}]+),\s*SPECIES_(\w+)\}",
                    evolutions.get(name, ""),
                )
            ],
            "egg_groups": list(dict.fromkeys(re.findall(r"EGG_GROUP_(\w+)", groups[1]))),
            "gender": gender[1].strip(),
        }
    return result

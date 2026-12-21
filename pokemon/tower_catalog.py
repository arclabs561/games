"""Extract normal Frontier templates and trainer pools from pinned Emerald source."""

import re
import subprocess
from pathlib import Path

from pokemon.emerald_pool import PRET_COMMIT

STATS = dict(HP="hp", ATTACK="atk", DEFENSE="def", SPEED="spe", SP_ATTACK="spa", SP_DEFENSE="spd")


def clean(path):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)


def constants(path):
    return {
        name: int(n) for name, n in re.findall(r"^#define\s+(\w+)\s+(\d+)\s*$", clean(path), re.M)
    }


def catalog(root: Path) -> tuple[dict[int, dict], dict[int, list[int]]]:
    """Return all templates and ordinary trainer pools, excluding -1 sentinels.

    Tokens retain their uppercase C suffixes. Moves include NONE slots.
    EVs are raw cartridge values, including 255. IVs and level depend on
    the battle schedule and are deliberately absent from these templates.
    """
    root = Path(root)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if revision != PRET_COMMIT:
        raise ValueError("Unexpected Emerald revision")
    directory = root / "src/data/battle_frontier"
    ids = constants(root / "include/constants/battle_frontier_mons.h")
    trainers = constants(root / "include/constants/battle_frontier_trainers.h")
    source = clean(root / "src/battle_tower.c")
    items = dict(re.findall(r"\[(BATTLE_FRONTIER_ITEM_\w+)\]\s*=\s*ITEM_(\w+)", source))
    sets = {}
    for name, body in re.findall(
        r"\[(FRONTIER_MON_\w+)\]\s*=\s*\{(.*?)\n\s*\}",
        clean(directory / "battle_frontier_mons.h"),
        re.S,
    ):
        fields = dict(re.findall(r"\.(\w+)\s*=\s*(\{[^}]*\}|[^,\n]+)", body))
        flags = re.findall(r"F_EV_SPREAD_(\w+)", fields["evSpread"])
        if len(flags) != len(set(flags)) or not 2 <= len(flags) <= 6:
            raise ValueError("Unexpected EV allocation")
        moves = re.findall(r"MOVE_(\w+)", fields["moves"])
        if len(moves) != 4:
            raise ValueError("Expected four move slots")
        if ids[name] in sets:
            raise ValueError("Duplicate template")
        sets[ids[name]] = dict(
            species=fields["species"].removeprefix("SPECIES_"),
            moves=moves,
            item=items[fields["itemTableId"]],
            nature=fields["nature"].removeprefix("NATURE_"),
            evs={stat: 510 // len(flags) if key in flags else 0 for key, stat in STATS.items()},
        )
    text = subprocess.check_output(
        [
            "cc",
            "-E",
            "-P",
            "-x",
            "c",
            "-include",
            str(root / "include/constants/battle_frontier_mons.h"),
            str(directory / "battle_frontier_trainer_mons.h"),
        ],
        text=True,
    )

    def expand(value):
        return [int(token.strip(), 0) for token in value.split(",") if token.strip()]

    pools = {}
    for name, body in re.findall(r"const u16 (\w+)\[\]\s*=\s*\{(.*?)\};", text, re.S):
        values = expand(body)
        if not values or values[-1] != -1 or -1 in values[:-1]:
            raise ValueError("Invalid pool terminator")
        pools[name] = values[:-1]
    allowed = {}
    for name, pool in re.findall(
        r"\[(FRONTIER_TRAINER_\w+)\]\s*=\s*\{.*?\.monSet\s*=\s*(\w+)\s*\}",
        clean(directory / "battle_frontier_trainers.h"),
        re.S,
    ):
        if trainers[name] in allowed:
            raise ValueError("Duplicate trainer")
        allowed[trainers[name]] = pools[pool]
    if set(sets) != set(range(ids["NUM_FRONTIER_MONS"])) or set(allowed) != set(
        range(trainers["FRONTIER_TRAINERS_COUNT"])
    ):
        raise ValueError("Incomplete catalog")
    if any(len(v) < 3 or any(i not in sets for i in v) for v in allowed.values()):
        raise ValueError("Invalid trainer pool")
    return sets, allowed

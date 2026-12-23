"""First level-50 Factory challenge with seeded rentals and optional exchanges."""

import copy
import itertools
import re
from pathlib import Path

from pokemon.emerald_pool import name
from pokemon.p12_panel import TowerPanel, display
from pokemon.tower_catalog import STATS, constants


def run(root, team, rng, battle):
    """Play seven battles using a disclosed deterministic rental selection policy."""
    root = Path(root)
    panel = TowerPanel(root)
    text = (root / "src/battle_factory.c").read_text()
    ids = constants(root / "include/constants/battle_frontier_mons.h")
    a, b = re.findall(
        r"\{(FRONTIER_MON_\w+),\s*(FRONTIER_MON_\w+)\}", text.split("sInitialRentalMonRanges")[1]
    )[0]
    low, high = ids[a], ids[b]
    match = re.search(r"sFixedIVTable.*?\{\s*\{(\d+),", text, re.S)
    if match is None:
        raise ValueError("Missing Factory IV table")
    iv = int(match[1])

    def draw(n, excluded=()):
        chosen = []
        used = set(excluded)
        items = set()
        while len(chosen) < n:
            key = low + rng.getrandbits(16) % (high - low + 1)
            mon = panel.sets[key]
            if (
                mon["species"] in used
                or mon["species"] == "UNOWN"
                or (mon["item"] != "NONE" and mon["item"] in items)
            ):
                continue
            chosen.append(key)
            used.add(mon["species"])
            items.add(mon["item"])
        return chosen

    def materialize(key):
        mon = panel.sets[key]
        pid = rng.getrandbits(32)
        while pid % 25 != panel.natures["NATURE_" + mon["nature"]]:
            pid = rng.getrandbits(32)
        abilities, ratio = panel.species[mon["species"]]
        ability = abilities[pid & 1] if abilities[1] != "NONE" else abilities[0]
        return dict(
            species=name(mon["species"]),
            level=50,
            nature=display(mon["nature"]),
            ability=display(ability),
            gender="N" if ratio == 255 else "F" if ratio == 254 or pid % 256 < ratio else "M",
            item="" if mon["item"] == "NONE" else display(mon["item"]),
            moves=[display(m) for m in mon["moves"] if m != "NONE"],
            evs=dict(mon["evs"]),
            ivs={s: iv for s in STATS.values()},
            happiness=0 if "FRUSTRATION" in mon["moves"] else 255,
        )

    def score(keys):
        # Template index is only a deterministic heuristic, never a strength estimate.
        return sum(keys)

    def legal(keys):
        species = [panel.sets[k]["species"] for k in keys]
        items = [panel.sets[k]["item"] for k in keys if panel.sets[k]["item"] != "NONE"]
        return len(set(species)) == len(species) and len(set(items)) == len(items)

    initial = draw(6)
    active = list(max(itertools.combinations(initial, 3), key=score))
    specimens = {k: materialize(k) for k in initial}
    events = [dict(kind="rentals", offered=initial, selected=active.copy())]
    excluded = [panel.sets[k]["species"] for k in initial]
    wins = 0
    for index in range(7):
        rival_ids = draw(3, excluded)
        rival = [materialize(k) for k in rival_ids]
        result = battle(copy.deepcopy([specimens[k] for k in active]), copy.deepcopy(rival))
        events.append(
            dict(
                kind="battle", number=index + 1, team=active.copy(), rival=rival_ids, result=result
            )
        )
        if result["capped"] or result["winner"] != "p1":
            break
        wins += 1
        if index == 6:
            break
        alternatives = [(score(active), None, None, active)]
        for slot in range(3):
            for k in rival_ids:
                candidate = active.copy()
                candidate[slot] = k
                if legal(candidate):
                    alternatives.append((score(candidate), slot, k, candidate))
        selected = max(alternatives, key=lambda x: x[0])
        if selected[1] is not None:
            slot, key = selected[1:3]
            specimens[key] = copy.deepcopy(rival[rival_ids.index(key)])
            events.append(dict(kind="exchange", slot=slot, outgoing=active[slot], incoming=key))
            active = selected[3]
        excluded = [panel.sets[k]["species"] for k in active + rival_ids]
    return dict(
        facility="factory",
        summary=dict(wins=wins, completed=wins == 7, rentals=6),
        events=events,
        limitations=[
            "First challenge only; later rental ranks and Noland are absent.",
            "Initial pool requires six distinct species; cartridge permits one duplicated species.",
            "Selection maximizes template indices, an arbitrary baseline policy.",
            "Trainer identity, scouting hints and shared cartridge RNG are approximated.",
        ],
    )

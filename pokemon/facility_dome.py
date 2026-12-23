"""Four-round Dome tournament with source dimensions and explicit proxy opponents."""

import copy
import itertools
import math
import re
from pathlib import Path

from pokemon.emerald_pool import name
from pokemon.emerald_streak import Streak
from pokemon.pokemon_types import chart
from pokemon.tower_catalog import constants


def select(team, rival, types):
    """Choose two using visible species typing only, with stable slot tie breaks."""
    effectiveness = chart(3)

    def hit(a, b):
        return max(
            math.prod(effectiveness[t].get(u, 1) for u in types[b["species"]])
            for t in types[a["species"]]
        )

    def score(pair):
        return sum(max(hit(team[i], foe) for i in pair) for foe in rival)

    return max(itertools.combinations(range(3), 2), key=score)


def run(root, team, rng, battle):
    root = Path(root)
    if len(team) != 3:
        raise ValueError("Dome entry requires three Pokémon")
    source = constants(root / "include/global.h")
    rules = constants(root / "include/constants/battle_dome.h")
    if source["DOME_TOURNAMENT_TRAINERS_COUNT"] != 16 or rules["DOME_BATTLE_PARTY_SIZE"] != 2:
        raise ValueError("Unexpected Dome dimensions")
    tower = Streak(root)
    info = (root / "src/data/pokemon/species_info.h").read_text()
    types = {
        name(species): list(dict.fromkeys(t.lower() for t in re.findall(r"TYPE_(\w+)", values)))
        for species, values in re.findall(
            r"\[SPECIES_(\w+)\]\s*=\s*\{.*?\.types\s*=\s*\{([^}]+)", info, re.S
        )
    }
    entrants: list[dict] = [{"id": 0, "trainer": None, "team": copy.deepcopy(team)}]
    for i in range(1, 16):
        trainer, rival = tower.draw(rng)
        entrants.append({"id": i, "trainer": trainer, "team": rival})
    bracket = entrants.copy()
    rng.shuffle(bracket)
    events = []
    wins = 0
    caps = 0
    for round_number in range(1, 5):
        advancing = []
        for a, b in zip(bracket[::2], bracket[1::2], strict=True):
            left, right = select(a["team"], b["team"], types), select(b["team"], a["team"], types)
            result = battle(
                [copy.deepcopy(a["team"][i]) for i in left],
                [copy.deepcopy(b["team"][i]) for i in right],
                trainer=b["trainer"],
                seed=[rng.getrandbits(32) for _ in range(4)],
                aiSeed=rng.getrandbits(32),
            )
            if result.get("capped") or result["winner"] not in ("p1", "p2"):
                caps += 1
                winner = b if a["id"] == 0 else a if b["id"] == 0 else rng.choice([a, b])
            else:
                winner = a if result["winner"] == "p1" else b
            if winner["id"] == 0:
                wins += 1
            events.append(
                dict(
                    round=round_number,
                    left=a["id"],
                    right=b["id"],
                    selected=[left, right],
                    winner=winner["id"],
                    battle=result,
                )
            )
            advancing.append(winner)
        bracket = advancing
    return dict(
        facility="dome",
        summary=dict(
            wins=wins, champion=bracket[0]["id"], completed=wins == 4, battles=15, caps=caps
        ),
        entrants=entrants,
        events=events,
        limitations=[
            "Single level-50 singles tournament. Tower trainer draws substitute for Dome pools and seeding.",
            "Scouting chooses two by species typing. It does not model the cartridge's opponent selection or tournament rating.",
            "All fifteen matches are simulated. Emerald resolves NPC matches with rating heuristics.",
            "Draws or caps eliminate the player. NPC ties use a seeded coin flip. Cartridge tie ratings are absent.",
            "No Tucker milestones or streak rewards. Every match starts healed.",
        ],
    )

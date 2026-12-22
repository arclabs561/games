"""Level-50 Tower schedule for a fresh save earning both symbols on this streak.

Uses independent random words, normal trainers only, and fresh enemy parties.
Excludes record mixing and apprentices. The caller must stop on loss and heal
its party between battles. This sampler does not implement the cartridge AI
or correlate personality generation with the cartridge PRNG.
"""

import re
from pathlib import Path

from pokemon.emerald_pool import name
from pokemon.p12_panel import TowerPanel, display
from pokemon.tower_catalog import STATS, clean, constants


def fixed_iv(trainer):
    if not 0 <= trainer < 300:
        raise ValueError("Unknown ordinary trainer")
    return 3 if trainer < 100 else min(21, 6 + 3 * ((trainer - 100) // 20)) if trainer < 220 else 31


class Streak(TowerPanel):
    def __init__(self, root):
        root = Path(root)
        super().__init__(root)
        text = clean(root / "src/battle_tower.c")
        ids = constants(root / "include/constants/battle_frontier_trainers.h")
        self.ranges = []
        for table in ("sFrontierTrainerIdRanges", "sFrontierTrainerIdRangesHard"):
            body = text.split(table + "[][2] =", 1)[1].split("};", 1)[0]
            self.ranges.append(
                [
                    (ids[a], ids[b])
                    for a, b in re.findall(
                        r"\{(FRONTIER_TRAINER_\w+),\s*(FRONTIER_TRAINER_\w+)\}", body
                    )
                ]
            )
        brain = clean(root / "src/frontier_util.c").split(
            "static const struct FrontierBrainMon sFrontierBrainsMons", 1
        )[1]
        brain = brain.split("[FRONTIER_FACILITY_TOWER] =", 1)[1].split(
            "[FRONTIER_FACILITY_DOME]", 1
        )[0]
        self.brains: list[dict] = []
        for body in re.findall(r"\{\s*\.species\s*=([\s\S]*?)\n\s*\},", brain):

            def token(prefix, body=body):
                return re.search(prefix + r"_(\w+)", body)[1]

            iv_match = re.search(r"\.fixedIV\s*=\s*(\w+)", body)
            ev_match = re.search(r"\.evs\s*=\s*\{([^}]+)", body)
            if not iv_match or not ev_match:
                raise ValueError("Missing brain stats")
            iv = iv_match[1]
            evs = list(map(int, ev_match[1].split(",")))
            self.brains.append(
                dict(
                    species=token("SPECIES"),
                    item=token("ITEM"),
                    nature=token("NATURE"),
                    iv=31 if iv == "MAX_PER_STAT_IVS" else int(iv),
                    evs=dict(zip(STATS.values(), evs, strict=True)),
                    moves=re.findall(r"MOVE_(\w+)", body),
                )
            )
        if len(self.brains) != 6 or any(len(v) != 8 for v in self.ranges):
            raise ValueError("Unexpected Tower source")

    def brain(self, rng, gold):
        team = []
        for mon in self.brains[3 * gold : 3 * gold + 3]:
            # Nature affects ability parity and gender through personality.
            personality = rng.getrandbits(32)
            while (
                personality % 25 != self.natures["NATURE_" + mon["nature"]]
                or (61226 ^ (personality >> 16) ^ (personality & 65535)) < 8
            ):
                personality = rng.getrandbits(32)
            abilities, ratio = self.species[mon["species"]]
            ability = abilities[personality & 1] if abilities[1] != "NONE" else abilities[0]
            team.append(
                dict(
                    species=name(mon["species"]),
                    level=50,
                    nature=display(mon["nature"]),
                    ability=display(ability),
                    gender="N"
                    if ratio == 255
                    else "F"
                    if ratio == 254 or personality % 256 < ratio
                    else "M",
                    item=display(mon["item"]),
                    moves=[display(m) for m in mon["moves"]],
                    evs=mon["evs"].copy(),
                    ivs={s: mon["iv"] for s in STATS.values()},
                    happiness=0 if "FRUSTRATION" in mon["moves"] else 255,
                )
            )
        return team

    def block(self, rng, wins):
        if type(wins) is not int or wins < 0 or wins % 7:
            raise ValueError("Wins must begin a seven-battle block")
        used = set()
        result = []
        for battle in range(7):
            number = wins + battle + 1
            if number == 35 or (number >= 70 and number % 35 == 0):
                result.append((1022, self.brain(rng, number >= 70)))
                continue
            low, high = self.ranges[battle == 6][min(wins // 7, 7)]
            trainer = low + rng.getrandbits(16) % (high - low + 1)
            while trainer in used:
                trainer = low + rng.getrandbits(16) % (high - low + 1)
            used.add(trainer)
            result.append(self.ordinary(rng, trainer))
        return result

    def ordinary(self, rng, trainer):
        return self.party(rng, trainer, fixed_iv(trainer))

"""Native opponents for each game, read from the pinned community reconstructions.

Blue and Gold have no battle facility, so their native challenge is the Pokémon League.
Sapphire, Emerald and Platinum have a Battle Tower. Trainers and parties are drawn from
the cartridge tables with independent random numbers, not the cartridge's own stream.
"""

import json
import random
import re
from functools import lru_cache
from pathlib import Path

from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import checkout
from pokemon.game_sources import SOURCES
from pokemon.tournament import GAMES
from pokemon.tower_catalog import STATS, clean

NATURES = """Hardy Lonely Brave Adamant Naughty Bold Docile Relaxed Impish Lax Timid Hasty
Serious Jolly Naive Modest Mild Quiet Bashful Rash Calm Gentle Sassy Careful Quirky""".split()


def title(token):
    return token.replace("_", " ").title()


def mon(species, level, moves, ivs, evs=None, **extra):
    base = dict(item="", nature="Hardy", slot=0, happiness=255)
    evs = evs or dict.fromkeys(STATS.values(), 0)
    return dict(base, species=species, level=level, moves=moves, ivs=ivs, evs=evs, **extra)


def early_ivs(attack, defense, speed, special):
    """Generation 1 and 2 values run from 0 to 15, and HP comes from the others' low bits."""
    hp = (attack & 1) << 3 | (defense & 1) << 2 | (speed & 1) << 1 | special & 1
    dvs = dict(hp=hp, atk=attack, spa=special, spd=special, spe=speed)
    return {k: 2 * v for k, v in dict(dvs, **{"def": defense}).items()}


def asm(path):
    return re.sub(r";[^\n]*", "", path.read_text())


class Blue:
    """Lorelei, Bruno, Agatha, Lance, then the rival with one of his three teams."""

    LEAGUE = ("Lorelei", "Bruno", "Agatha", "Lance", "Rival3")

    def __init__(self, root):
        text = asm(root / "data/trainers/parties.asm")
        self.parties = {}
        for name in self.LEAGUE:
            body = text.split(f"\n{name}Data:", 1)[1].split("Data:", 1)[0]
            rows = re.findall(r"db \$FF, ([^\n]+), 0", body)
            self.parties[name] = [
                [(int(a), b) for a, b in re.findall(r"(\d+), (\w+)", row)] for row in rows
            ]
        special = asm(root / "data/trainers/special_moves.asm").split("TeamMoves:", 1)[1]
        self.special = dict(re.findall(r"db (\w+),\s*(\w+)", special))
        self.learned = asm(root / "data/pokemon/evos_moves.asm")
        self.stats = root / "data/pokemon/base_stats"

    def moves(self, species, level):
        """Moves of a party member: its first moves, then each later one replaces the oldest."""
        first = re.search(r"db ([^\n]+)\n\s*db GROWTH", asm(self.stats / f"{species.lower()}.asm"))
        assert first
        moves = [m.strip() for m in first[1].split(",") if m.strip() != "NO_MOVE"]
        label = species.title().replace("_", "") + "EvosMoves:"
        blocks = self.learned.split("\n" + label, 1)[1].split("EvosMoves:", 1)[0]
        learnset = re.split(r"\n\s*db 0\s*\n", blocks)[1]
        for at, move in re.findall(r"db (\d+), (\w+)", learnset):
            if int(at) <= level and move not in moves:
                moves = [*moves, move][-4:]
        return moves

    def party(self, name, rng):
        rows = self.parties[name]
        row = rows[rng.randrange(len(rows))]
        team = [[level, species, self.moves(species, level)] for level, species in row]

        def third(index, move):
            moves = team[index][2]
            moves[2:3] = [move]

        if name == "Rival3":
            third(0, "SKY_ATTACK")
            starter = team[5][1]
            third(
                5,
                dict(VENUSAUR="MEGA_DRAIN", CHARIZARD="FIRE_BLAST", BLASTOISE="BLIZZARD")[starter],
            )
        else:
            third(4, self.special[name.upper()])
        ivs = early_ivs(9, 8, 8, 8)
        return [
            mon(title(s), level, [title(m.removesuffix("_M")) for m in moves], ivs)
            for level, s, moves in team
        ]

    def block(self, rng, wins):
        return [(name, self.party(name, rng)) for name in self.LEAGUE]


class Gold:
    """Will, Koga, Bruno, Karen, then Lance. Their sets are written out in full."""

    LEAGUE = ("Will", "Koga", "Bruno", "Karen", "Champion")

    def __init__(self, root):
        text = asm(root / "data/trainers/parties.asm")
        dvs = (root / "data/trainers/dvs.asm").read_text()
        self.teams = []
        for name in self.LEAGUE:
            body = text.split(f"\n{name}Group:", 1)[1].split("db -1", 1)[0]
            rows = re.findall(r"db (\d+), (\w+),\s*(\w+), (\w+), (\w+), (\w+)", body)
            values = re.search(rf"dn\s+(\d+),\s*(\d+),\s*(\d+),\s*(\d+) ; {name.upper()}\n", dvs)
            assert values
            ivs = early_ivs(*map(int, values.groups()))
            self.teams.append(
                (
                    name,
                    [
                        mon(
                            title(species),
                            int(level),
                            [title(m.removesuffix("_M")) for m in moves if m != "NO_MOVE"],
                            ivs,
                        )
                        for level, species, *moves in rows
                    ],
                )
            )

    def block(self, rng, wins):
        return self.teams


class Sapphire:
    """FillBattleTowerTrainerParty and ChooseNextBattleTowerTrainer at level 50."""

    # First trainer number above the group, IVs, first template, templates in the pool.
    GROUPS = [(20, 6, 0, 60), (30, 9, 30, 60), (40, 12, 60, 60), (50, 15, 90, 60)] + [
        (60, 18, 120, 60),
        (70, 21, 150, 60),
        (80, 31, 180, 60),
        (100, 31, 200, 100),
    ]

    def __init__(self, root):
        self.sets = []
        text = clean(root / "src/data/battle_tower/level_50_mons.h")
        for body in re.findall(r"\.species(.*?)\.nature", text, re.S):
            species, item, flags = re.findall(
                r"= SPECIES_(\w+),\s*\.heldItem = BATTLE_TOWER_ITEM_(\w+),\s*\.teamFlags = (\w+)",
                body,
            )[0]
            spread = re.findall(r"F_EV_SPREAD_(\w+)", body)
            moves = [title(m) for m in re.findall(r"MOVE_(\w+)", body) if m != "NONE"]
            evs = {v: 510 // len(spread) if k in spread else 0 for k, v in STATS.items()}
            held_item = "" if item == "NONE" else title(item)
            self.sets.append((title(species), held_item, int(flags, 0), moves, evs))
        trainers = clean(root / "src/data/battle_tower/trainers.h")
        self.flags = [int(x, 0) for x in re.findall(r"\.teamFlags = (\w+)", trainers)]
        if len(self.sets) != 300 or len(self.flags) != 100:
            raise ValueError("Unexpected Sapphire Tower tables")

    def party(self, trainer, rng):
        _, iv, first, size = next(g for g in self.GROUPS if trainer < g[0])
        need, team = self.flags[trainer], []
        while len(team) < 3:
            species, item, flags, moves, evs = self.sets[first + rng.randrange(256) * size // 256]
            if flags & need != need or any(m["species"] == species for m in team):
                continue
            if item and any(m["item"] == item for m in team):
                continue
            # The cartridge ignores the nature printed in the template and rolls one.
            extra = dict(item=item, nature=rng.choice(NATURES), slot=rng.randrange(2))
            ivs = dict.fromkeys(STATS.values(), iv)
            team.append(mon(species, 50, moves, ivs, evs, **extra))
        # A party with Frustration is built with friendship 0 from that member on.
        for i in range(3):
            if any("Frustration" in m["moves"] for m in team[: i + 1]):
                team[i]["happiness"] = 0
        return team

    def block(self, rng, wins):
        rounds, used, result = wins // 7, set(), []
        while len(result) < 7:
            if rounds >= 7:
                trainer = 70 + rng.randrange(256) * 30 // 256
            elif len(result) == 6:
                trainer = 20 + 10 * rounds + (rng.randrange(256) * 5 >> 7)
            else:
                trainer = 10 * rounds + (rng.randrange(256) * 5 >> 6)
            if trainer not in used:
                used.add(trainer)
                result.append((trainer, self.party(trainer, rng)))
        return result


class Platinum:
    """BattleTower_GetOpponentTrainerID and BattleTower_CreateRandomTrainerParty, singles."""

    def __init__(self, root):
        ids = (root / "generated/frontier_trainers.txt").read_text().split()
        code = clean(root / "src/battle_tower_trainers.c")
        self.numbers = {name.split("=")[0]: i for i, name in enumerate(ids)}

        def pools(name):
            body = code.split(name + "[][2] =", 1)[1].split("};", 1)[0]
            pairs = re.findall(r"\{ (\w+), (\w+) \}", body)
            return [(self.numbers[a], self.numbers[b]) for a, b in pairs]

        self.ordinary = pools("sBattleTowerOpponentPools")
        self.boss = pools("sBattleTowerBossOpponentPools")
        folder = root / "res/trainers/frontier"
        self.trainers = {
            i: json.loads(
                (
                    folder / "data" / f"{name.removeprefix('FRONTIER_TRAINER_').lower()}.json"
                ).read_text()
            )["availableSets"]
            for name, i in self.numbers.items()
            if i < 307
        }
        self.sets = lru_cache(None)(
            lambda k: json.loads((folder / "pokemon" / f"{k}.json").read_text())
        )
        self.palmer = [
            self.numbers[f"FRONTIER_TRAINER_TOWER_TYCOON_PALMER_{k}"] for k in ("SILVER", "GOLD")
        ]
        if len(self.ordinary) != 8 or len(self.boss) != 8:
            raise ValueError("Unexpected Platinum Tower pools")

    def party(self, trainer, rng):
        pool = [k for k in self.trainers[trainer] if k != "none_1"]
        iv = 3 if trainer < 100 else min(31, 6 + 3 * ((trainer - 100) // 20))
        iv = 31 if trainer >= 220 else iv
        team, repeats = [], 0
        while len(team) < 3:
            s = self.sets(pool[rng.randrange(len(pool))])
            species, item = s["species"], s["item"]
            if any(m["species"] == species for m in team):
                continue
            if repeats < 50 and item != "ITEM_NONE" and any(m["item"] == item for m in team):
                repeats += 1
                continue
            team.append(s)
        reserved = ("Bright Powder", "Lum Berry", "Leftovers")
        keys = dict(
            hp="hp",
            attack="atk",
            defense="def",
            speed="spe",
            special_attack="spa",
            special_defense="spd",
        )
        result = []
        for i, s in enumerate(team):
            item = "" if s["item"] == "ITEM_NONE" else title(s["item"].removeprefix("ITEM_"))
            each = min(255, 510 // max(1, sum(s["evFlags"].values())))
            evs = {keys[k]: each if on else 0 for k, on in s["evFlags"].items()}
            moves = [title(m.removeprefix("MOVE_")) for m in s["moves"] if m != "MOVE_NONE"]
            result.append(
                mon(
                    title(s["species"].removeprefix("SPECIES_")),
                    50,
                    moves,
                    dict.fromkeys(STATS.values(), iv),
                    evs,
                    item=reserved[i] if repeats >= 50 else item,
                    nature=title(s["nature"].removeprefix("NATURE_")),
                    slot=rng.randrange(2),
                    happiness=0 if "Frustration" in moves else 255,
                    form=s["form"],
                )
            )
        return result

    def block(self, rng, wins):
        rounds, used, result = wins // 7, set(), []
        while len(result) < 7:
            last = len(result) == 6
            if last and rounds in (2, 6):
                trainer = self.palmer[rounds == 6]
            else:
                low, high = (self.boss if last and rounds < 7 else self.ordinary)[min(rounds, 7)]
                trainer = low + rng.getrandbits(16) % (high - low + 1)
            if trainer not in used:
                used.add(trainer)
                result.append((trainer, self.party(trainer, rng)))
        return result


READERS = dict(blue=Blue, gold=Gold, sapphire=Sapphire, emerald=Streak, platinum=Platinum)


def reader(game, deps):
    """Open one game's opponents after checking its source against the pinned commit."""
    source = GAMES[game]["source"]
    root = Path(deps).resolve() / source
    checkout(root, "", SOURCES[source][2])
    return READERS[game](root)


def native(spec, source, label, battles):
    """The first `battles` opponents of one run. The label fixes every draw."""
    rng = random.Random(label)
    parties = []
    while len(parties) < battles:
        parties += [party for _, party in source.block(rng, len(parties))]
    return parties[:battles]

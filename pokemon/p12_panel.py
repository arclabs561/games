"""Late ordinary Tower opponents under independent uniform RNG words.

Uses trainers 200–299 for a first ordinary battle at level 50. Reproduces
16-bit modulo ticket weights and sequential species/item rejection. Excludes
Brains, record mixing, apprentices, challenge history and cartridge PRNG
correlations. Caller supplies a separate frozen evaluation RNG and player.
"""

import random
import re
from pathlib import Path

from pokemon.emerald_pool import name
from pokemon.tower_catalog import STATS, catalog, clean, constants


def display(token):
    if token == "SMELLING_SALT":
        return "Smelling Salts"
    return token.replace("_", " ").title()


class TowerPanel:
    def __init__(self, root: Path, *, open_level: int | None = None):
        if open_level is not None and (type(open_level) is not int or not 60 <= open_level <= 100):
            raise ValueError("Open Level opponents require level 60 through 100")
        self.open_level = open_level
        self.sets, self.trainers = catalog(root)
        self.natures = constants(root / "include/constants/pokemon.h")
        self.species = {}
        source = clean(root / "src/data/pokemon/species_info.h")
        for species, body in re.findall(
            r"\[SPECIES_(?!NONE\])(\w+)\]\s*=\s*\{(.*?)\n\s*\}", source, re.S
        ):
            abilities = re.search(r"\.abilities\s*=\s*\{([^}]+)\}", body)
            ratio = re.search(r"\.genderRatio\s*=\s*([^,]+)", body)
            if not abilities or not ratio:
                continue
            values = re.findall(r"ABILITY_(\w+)", abilities[1])
            raw = ratio[1].strip()
            if raw.startswith("PERCENT_FEMALE"):
                match = re.search(r"[\d.]+", raw)
                if not match:
                    raise ValueError("Missing gender percentage")
                gender = min(254, int(float(match[0]) * 255 / 100))
            else:
                gender = {"MON_MALE": 0, "MON_FEMALE": 254, "MON_GENDERLESS": 255}.get(raw)
                if gender is None:
                    gender = int(raw, 0)
            self.species[species] = values, gender

    def draw(self, rng: random.Random):
        trainer = 200 + rng.getrandbits(16) % 100
        return self.party(rng, trainer, 21 if trainer < 220 else 31)

    def party(self, rng, trainer, iv):
        tickets = self.trainers[trainer]
        selected = []
        used_species, used_items = set(), set()
        while len(selected) < 3:
            template = tickets[rng.getrandbits(16) % len(tickets)]
            if self.open_level is None and template > 849:
                continue
            mon = self.sets[template]
            if mon["species"] in used_species or (
                mon["item"] != "NONE" and mon["item"] in used_items
            ):
                continue
            used_species.add(mon["species"])
            used_items.add(mon["item"])
            personality = rng.getrandbits(32)
            nature = self.natures["NATURE_" + mon["nature"]]
            while personality % 25 != nature:
                personality = rng.getrandbits(32)
            abilities, ratio = self.species[mon["species"]]
            ability = abilities[personality & 1] if abilities[1] != "NONE" else abilities[0]
            gender = (
                "N" if ratio == 255 else "F" if ratio == 254 or personality % 256 < ratio else "M"
            )
            selected.append(
                dict(
                    species=name(mon["species"]),
                    level=self.open_level or 50,
                    nature=display(mon["nature"]),
                    ability=display(ability),
                    gender=gender,
                    item="" if mon["item"] == "NONE" else display(mon["item"]),
                    moves=[display(m) for m in mon["moves"] if m != "NONE"],
                    evs=dict(mon["evs"]),
                    ivs={s: iv for s in STATS.values()},
                    happiness=0 if "FRUSTRATION" in mon["moves"] else 255,
                )
            )
        return trainer, selected

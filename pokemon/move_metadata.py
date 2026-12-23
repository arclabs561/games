"""Read Emerald move facts from a local pret checkout, without bundling assets."""

import re
from pathlib import Path

SPECIAL_TYPES = frozenset(
    {"Fire", "Water", "Grass", "Electric", "Ice", "Psychic", "Dragon", "Dark"}
)
POWER_NOTES = {
    "HIDDEN_POWER": "Type and power (30–70) depend on IVs; category follows the resulting type.",
    "RETURN": "Power increases with friendship, up to 102.",
    "FRUSTRATION": "Power decreases with friendship, up to 102.",
    "FLAIL": "Power rises as the user loses HP (20–200).",
    "REVERSAL": "Power rises as the user loses HP (20–200).",
    "LOW_KICK": "Power depends on target weight (20–120).",
    "MAGNITUDE": "Random power (10–150); hits adjacent battlers.",
    "PRESENT": "Random power (40, 80 or 120), or heals the target.",
    "SPIT_UP": "Power is 100 per Stockpile; fails without a stockpile.",
    "ERUPTION": "Power scales with the user's remaining HP, up to 150.",
    "WATER_SPOUT": "Power scales with the user's remaining HP, up to 150.",
    "FURY_CUTTER": "Power doubles with consecutive successful uses, up to 160.",
    "ROLLOUT": "Power doubles on successive hits; Defense Curl doubles it again.",
    "ICE_BALL": "Power doubles on successive hits; Defense Curl doubles it again.",
    "BEAT_UP": "Uses eligible party members' base Attack and target base Defense.",
    "WEATHER_BALL": "Weather changes type and can double power; category follows type.",
}
DAMAGE_NOTES = {
    "SONIC_BOOM": "Deals 20 HP of damage.",
    "DRAGON_RAGE": "Deals 40 HP of damage.",
    "SEISMIC_TOSS": "Damage equals user level.",
    "NIGHT_SHADE": "Damage equals user level.",
    "PSYWAVE": "Damage varies with user level.",
    "SUPER_FANG": "Removes half the target's current HP, rounded down (minimum 1).",
    "ENDEAVOR": "Reduces target HP to user HP; fails if target HP is not higher.",
    "COUNTER": "Returns twice the physical damage received this turn.",
    "MIRROR_COAT": "Returns twice the special damage received this turn.",
    "BIDE": "Stores damage for two turns, then returns twice that damage.",
}


def metadata(root: Path) -> dict:
    """Map MOVE_ token suffixes to Gen III facts; power is the raw table value.

    Effect, target and flags are normalized source codes. Accuracy zero means
    no ordinary accuracy check, not zero hit probability. Status moves have
    power zero; power one often marks a special damage calculation.
    """
    root = Path(root)
    names = dict(
        re.findall(
            r'\[MOVE_(\w+)\]\s*=\s*_\("([^"\n]+)"\)',
            (root / "src/data/text/move_names.h").read_text(),
        )
    )
    source = (root / "src/data/battle_moves.h").read_text()
    result = {}
    for token, body in re.findall(r"\[MOVE_(\w+)\]\s*=\s*\{(.*?)\}", source, re.S):
        if token == "NONE":
            continue
        fields = dict(re.findall(r"\.(\w+)\s*=\s*([^,]+),", body))
        power = int(fields["power"])
        move_type = fields["type"].strip().removeprefix("TYPE_").title()
        effect = fields["effect"].strip().removeprefix("EFFECT_")
        notes = []
        if token in POWER_NOTES:
            notes.append(POWER_NOTES[token])
        if token in DAMAGE_NOTES:
            notes.append(DAMAGE_NOTES[token])
        if effect == "OHKO":
            notes.append("One-hit KO; accuracy depends on level and fails against higher levels.")
        if int(fields["accuracy"]) == 0:
            notes.append("Bypasses the ordinary accuracy check; other failure rules still apply.")
        if effect in {"MULTI_HIT", "DOUBLE_HIT", "TWINEEDLE", "TRIPLE_KICK"}:
            notes.append("Listed power is per hit.")
        result[token] = {
            "name": names[token].title(),
            "type": move_type,
            "category": "Status"
            if power == 0
            else ("Special" if move_type in SPECIAL_TYPES else "Physical"),
            "power": power,
            "accuracy": int(fields["accuracy"]),
            "pp": int(fields["pp"]),
            "priority": int(fields["priority"]),
            "effect": effect,
            "target": fields["target"].strip().removeprefix("MOVE_TARGET_"),
            "secondary_chance": int(fields["secondaryEffectChance"]),
            "flags": re.findall(r"FLAG_(\w+)", fields["flags"]),
            "power_kind": "variable"
            if token in POWER_NOTES
            else (
                "special_damage"
                if token in DAMAGE_NOTES or effect == "OHKO"
                else "none"
                if power == 0
                else "fixed_base"
            ),
            "caveats": notes,
        }
    if len(result) != 354:
        raise ValueError(f"Expected 354 Emerald moves, found {len(result)}")
    return result

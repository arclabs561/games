"""One definition of a tournament, for any Pokémon game.

A tournament states its battle rules, allowed teams, opponents, schedule, public
information and score. It says nothing about who enters. An entry is a team and the
name of the program that plays it, so either can change while the other stays fixed.
See results/tournaments.md for what each field means and what is left out.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
FOLDER = HERE / "tournaments"
FORMATS = ("native", "climb", "round-robin")
# The simulator rules for each game. Sapphire and Platinum have their own small rule sets.
GAMES: dict[str, dict] = {
    "blue": dict(generation=1, rules="gen1", source="pokered"),
    "gold": dict(generation=2, rules="gen2", source="pokegold"),
    "sapphire": dict(generation=3, rules="gen3rs", source="pokeruby"),
    "emerald": dict(generation=3, rules="gen3", source="pokeemerald"),
    "platinum": dict(generation=4, rules="gen4pt", source="pokeplatinum"),
}
FIELDS = {
    "name": str,
    "game": str,
    "format": str,
    "rules": dict,
    "teams": dict,
    "opponents": dict,
    "schedule": dict,
    "information": str,
    "score": str,
}
RULES = {"simulator": str, "style": str, "level": int, "turns": int}
TEAMS = {"size": int, "access": str, "repeats": str, "banned": list}
OPPONENTS = {"parties": str, "choices": str}
# battles 0 means no end. In a climb the opponents gain `rise` levels every battle, and the
# simulator accepts levels above 100, so there is always a harder battle to come.
SCHEDULE = {"battles": int, "start": int, "rise": int, "between": str, "stop": str}
PARTIES = ("league", "tower", "generated", "entrants")
CHOICES = ("gen1-script", "gen3-script", "estimate", "entrant")


def exact(value, fields, where):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(f"{where} needs exactly {sorted(fields)}")
    for key, kind in fields.items():
        if type(value[key]) is not kind:
            raise ValueError(f"{where}.{key} must be {kind.__name__}")


def check(spec):
    """Reject a definition with a missing, unknown or contradictory field."""
    exact(spec, FIELDS, "tournament")
    exact(spec["rules"], RULES, "rules")
    exact(spec["teams"], TEAMS, "teams")
    exact(spec["opponents"], OPPONENTS, "opponents")
    exact(spec["schedule"], SCHEDULE, "schedule")
    if spec["game"] not in GAMES or spec["format"] not in FORMATS:
        raise ValueError("Unknown game or format")
    if spec["name"] != f"{spec['game']}-{spec['format']}":
        raise ValueError("Name must be the game and format")
    rules, teams, schedule = spec["rules"], spec["teams"], spec["schedule"]
    if rules["simulator"] != GAMES[spec["game"]]["rules"] or rules["style"] != "singles":
        raise ValueError("Rules do not match the game")
    if not 1 <= rules["level"] <= 100 or not 1 <= rules["turns"] <= 1000:
        raise ValueError("Level or turn limit out of range")
    if not 1 <= teams["size"] <= 6 or teams["access"] != "trades":
        raise ValueError("Unsupported team rule")
    if teams["repeats"] not in ("none", "species-only", "any"):
        raise ValueError("Unknown repeat rule")
    if spec["opponents"]["parties"] not in PARTIES or spec["opponents"]["choices"] not in CHOICES:
        raise ValueError("Unknown opponent source")
    if schedule["battles"] < 0 or schedule["between"] != "full-heal":
        raise ValueError("Unsupported schedule")
    climb = spec["format"] == "climb"
    if climb != (schedule["start"] > 0 and schedule["rise"] > 0 and schedule["battles"] == 0):
        raise ValueError("A climb, and only a climb, rises without end")
    if climb != (spec["opponents"]["parties"] == "generated"):
        raise ValueError("Only a climb uses generated opponents")
    robin = spec["format"] == "round-robin"
    if robin != (spec["opponents"] == dict(parties="entrants", choices="entrant")):
        raise ValueError("Only a round robin is played among its entrants")
    if schedule["stop"] != ("never" if robin else "first-non-win"):
        raise ValueError("Stop rule does not match the format")
    if spec["score"] != ("match-win-share" if robin else "wins-before-first-non-win"):
        raise ValueError("Score does not match the format")
    if spec["information"] != "public":
        raise ValueError("Players may see only public information")
    return spec


def load(name):
    return check(json.loads((FOLDER / f"{name}.json").read_text()))


def names():
    return [f"{game}-{form}" for game in GAMES for form in FORMATS]


def check_team(spec, team):
    """Entry rules that need no simulator. The worker also checks legality of each set."""
    limits = spec["teams"]
    species = [m["species"] for m in team]
    items = [m["item"] for m in team if m["item"]]
    if len(team) != limits["size"]:
        raise ValueError(f"{spec['name']} takes {limits['size']} Pokémon")
    if set(species) & set(limits["banned"]):
        raise ValueError("Banned species")
    if limits["repeats"] != "any" and len(set(species)) != len(species):
        raise ValueError("Repeated species")
    if limits["repeats"] == "none" and len(set(items)) != len(items):
        raise ValueError("Repeated item")
    return team


def opponent_level(spec, index):
    """Level of the opponents in battle `index`, counted from zero, or None if the source sets it."""
    schedule = spec["schedule"]
    return schedule["start"] + schedule["rise"] * index if schedule["rise"] else None


def streak(played):
    """Wins before the first battle that was not won. A turn limit is not a win."""
    wins = 0
    for battle in played:
        if battle["winner"] != "p1" or battle["capped"]:
            break
        wins += 1
    return wins

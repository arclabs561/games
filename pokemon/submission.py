"""Build a team from a versioned preparation recipe and replay one fixed Tower match."""

import argparse
import json
import random
import subprocess
from pathlib import Path

from pokemon import emerald_encounters as encounters
from pokemon import move_inventory, move_metadata, move_routes, move_sources
from pokemon.emerald_eligibility import validate
from pokemon.emerald_pool import BANNED, PRET_COMMIT, name
from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import checkout, verify_engine
from pokemon.sources import SHOWDOWN_COMMIT
from pokemon.stat_goals import STATS


def fields(obj, keys):
    if not isinstance(obj, dict) or set(obj) != set(keys.split()):
        raise ValueError(f"Expected exactly {keys}")


def catch(root, maps, request):
    location, target, seed = request["map"], request["catch"], request["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected a uint32 sampling seed")
    if not any(s["species"] == "SPECIES_" + target for s in maps.get(location, [])):
        raise ValueError("No ordinary land encounter here")
    rng = random.Random(seed)
    for count in range(1, 10001):
        mon = encounters.roll(root, location, rng.getrandbits(32))
        if mon["species"] == target:
            return dict(mon, encounters=count)
    raise ValueError("Encounter budget exhausted")


def training_witness(origin, allocation, cap=50):
    """Schedule teaching before each ordinary level evolution, retaining four moves."""
    path = max((r["route"]["path"] for r in allocation), key=len)
    level = origin["level"]
    events: list[dict] = []
    arrival = level
    for i, (stage, method, threshold) in enumerate(path):
        if i:
            if method != "EVO_LEVEL":
                raise ValueError("Training witness requires ordinary level evolution")
            level = max(level, arrival + 1, int(threshold))
            events.append(dict(action="evolve", species=stage, level=level))
        arrival = level
        for row in sorted(
            (r for r in allocation if r["route"]["stage"] == stage),
            key=lambda r: r["route"]["level"],
        ):
            route = row["route"]
            level = max(level, route["level"])
            events.append(
                dict(
                    action="teach",
                    species=stage,
                    level=level,
                    move=row["move"],
                    method=route["kind"],
                    reminder=route["kind"] == "level" and route["level"] <= arrival,
                )
            )
    if level > cap:
        raise ValueError("Teaching and evolution exceed the level cap")
    events.append(dict(action="train", species=path[-1][0], level=cap))
    return events


def emerald(root, team):
    if not isinstance(team, list) or len(team) != 3:
        raise ValueError("Tower singles requires three members")
    for row in team:
        fields(row, "species catch map seed moves vitamins")
        if any(not isinstance(row[k], str) for k in ("species", "catch", "map")):
            raise ValueError("Expected species and location names")
        if name(row["species"]) in BANNED:
            raise ValueError("Banned species")
    if len({row["species"] for row in team}) != 3:
        raise ValueError("Duplicate species")
    sources, inventory = move_sources.load(root), move_inventory.inventory(root)
    moves, maps = move_metadata.metadata(root), encounters.tables(root)
    origins, party, requests = [], [], []
    for row in team:
        key, attacks, vitamins = row["species"], row["moves"], row["vitamins"]
        if (
            key not in sources
            or not isinstance(attacks, list)
            or len(attacks) != 4
            or any(not isinstance(m, str) or m not in moves for m in attacks)
        ):
            raise ValueError("Expected a source species and four Emerald moves")
        if not isinstance(vitamins, dict) or any(
            k not in STATS or type(n) is not int or not 0 <= n <= 10 for k, n in vitamins.items()
        ):
            raise ValueError("Use zero to ten vitamins per stat")
        mon = catch(root, maps, row)
        origins.append(mon)
        requests.append((key, 50, attacks))
        party.append(
            dict(
                species=name(key),
                level=50,
                item="",
                gender=mon["gender"],
                nature=mon["nature"],
                ability=encounters.evolved_ability(root, key, mon["ability_slot"])
                .replace("_", " ")
                .title(),
                moves=[moves[m]["name"] for m in attacks],
                ivs=mon["ivs"],
                evs={k: 10 * vitamins.get(k, 0) for k in STATS},
                happiness=255,
            )
        )
    validate(party)
    copies = {r["id"]: 1 for r in inventory["machines"].values() if r["consumed"]}
    plan = move_routes.team_plan(
        sources,
        inventory,
        requests,
        copies=copies,
        start=[(m["species"], m["level"]) for m in origins],
    )
    if not plan["feasible"]:
        raise ValueError("No joint teaching plan under one copy per TM")
    return dict(
        team=party,
        origins=origins,
        teaching=plan["allocation"],
        training=[
            training_witness(mon, [r for r in plan["allocation"] if r["member"] == i])
            for i, mon in enumerate(origins)
        ],
        vitamins=sum(sum(row["vitamins"].values()) for row in team),
        rare_candies=sum(50 - m["level"] for m in origins),
    )


def run_emerald(data, deps):
    root, engine = deps.resolve() / "pokeemerald", deps.resolve() / "showdown"
    checkout(root, "", PRET_COMMIT)
    checkout(engine, "", SHOWDOWN_COMMIT)
    compiled = verify_engine(engine / "dist/sim")
    result = emerald(root, data["team"])
    game = schedule(Streak(root), "submission-v1", 7, True)[0]
    jobs = [dict(check=[result["team"]]), dict(games=[dict(game, team=result["team"], trace=True)])]
    out = subprocess.check_output(
        ["node", str(WORKER), str(engine / "dist/sim"), str(root)],
        text=True,
        input="".join(json.dumps(job) + "\n" for job in jobs),
        timeout=30,
    )
    count, (battle,) = map(json.loads, out.splitlines())
    if count != 1 or battle["capped"]:
        raise ValueError("Incomplete submission check")
    return dict(
        recipe=data,
        compiled=compiled,
        emerald=PRET_COMMIT,
        showdown=SHOWDOWN_COMMIT,
        **result,
        opponent=game,
        battle=battle,
    )


FORMATS = {("emerald", "tower-singles-50"): run_emerald}


def submit(data, deps):
    fields(data, "version game format team")
    if not isinstance(data["game"], str) or not isinstance(data["format"], str):
        raise ValueError("Expected game and format names")
    adapter = FORMATS.get((data["game"], data["format"]))
    if type(data["version"]) is not int or data["version"] != 1 or adapter is None:
        raise ValueError("Unsupported submission version, game or format")
    return adapter(data, deps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--deps", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            submit(json.loads(args.recipe.read_bytes()), args.deps), sort_keys=True, indent=2
        )
    )

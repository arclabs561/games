"""Read Emerald move resources from pret source."""

import re
from pathlib import Path


def inventory(root: Path) -> dict:
    """Return machine and tutor economics keyed by raw move token."""
    root = Path(root)
    definitions = (root / "include/constants/tms_hms.h").read_text()
    scripts = {
        str(p.relative_to(root)): p.read_text()
        for p in sorted((root / "data/maps").glob("*/scripts.inc"))
    }
    scripts["data/scripts/item_ball_scripts.inc"] = (
        root / "data/scripts/item_ball_scripts.inc"
    ).read_text()
    items = (root / "src/data/items.h").read_text()
    machines = {}
    for kind, count in [("TM", 50), ("HM", 8)]:
        section = definitions.split(f"#define FOREACH_{kind}(F)", 1)[1].split("#define", 1)[0]
        moves = re.findall(r"F\((\w+)\)", section)
        if len(moves) != count:
            raise ValueError(f"Expected {count} {kind} definitions")
        for number, move in enumerate(moves, 1):
            token = f"ITEM_{kind}_{move}"
            routes = []
            for path, script in scripts.items():
                for match in re.finditer(rf"(?:giveitem|finditem|\.2byte)\s+{token}\b", script):
                    shop = match.group().startswith(".2byte")
                    labels = re.findall(r"^(\w+)::", script[: match.start()], re.M)
                    location = (
                        path.split("/")[-2]
                        if "/maps/" in path
                        else labels[-1].split("_EventScript")[0]
                    )
                    price = re.search(rf"\[{token}\].*?\.price = (\d+)", items, re.S)
                    routes.append(
                        dict(
                            location=location,
                            repeatable=shop or kind == "HM",
                            cost=f"{price[1]} money" if shop and price else "free",
                            source=path,
                        )
                    )
            corner = scripts["data/maps/MauvilleCity_GameCorner/scripts.inc"]
            coins = re.search(rf"\.set TM_{move}_COINS,\s*(\d+)", corner)
            if coins:
                routes.append(
                    dict(
                        location="MauvilleCity_GameCorner",
                        repeatable=True,
                        cost=f"{coins[1]} coins",
                        source="data/maps/MauvilleCity_GameCorner/scripts.inc",
                    )
                )
            if move in ("RETURN", "FRUSTRATION"):
                routes.append(
                    dict(
                        location="PacifidlogTown_House2",
                        repeatable=True,
                        cost="free; shared weekly reward",
                        condition="working clock; friendship >=150"
                        if move == "RETURN"
                        else "working clock; friendship <50",
                        source="data/maps/PacifidlogTown_House2/scripts.inc",
                    )
                )
            levels = {"REST": "51–70", "FOCUS_PUNCH": "71–90", "EARTHQUAKE": "91–100"}
            if move in levels:
                routes.append(
                    dict(
                        location="Pickup",
                        repeatable=True,
                        cost="rare random Pickup reward",
                        condition=f"Pickup level {levels[move]}",
                        source="src/battle_script_commands.c",
                    )
                )
            best = next((r for r in routes if r["repeatable"]), routes[0] if routes else {})
            machines[move] = dict(
                id=f"{kind}{number:02}",
                repeatable=any(r["repeatable"] for r in routes),
                cost=best.get("cost", "unknown"),
                location=best.get("location", "unknown"),
                availability="verified routes" if routes else "uncertain",
                consumed=kind == "TM",
                routes=routes,
            )
    tutors = {}
    ordinary = (root / "data/scripts/move_tutors.inc").read_text()
    for label, body in re.findall(r"^(\w+)::\n(.*?)(?=^\w+::|\Z)", ordinary, re.M | re.S):
        match = re.search(r"setvar VAR_0x8005, TUTOR_MOVE_(\w+)", body)
        if match:
            move = match[1]
            tutors[move] = dict(
                id=f"TUTOR_{move}",
                repeatable=False,
                cost="free; once per save",
                location=label.split("_EventScript")[0],
                availability="verified",
                source="data/scripts/move_tutors.inc",
            )
    field = (root / "src/field_specials.c").read_text()
    lounge = scripts["data/maps/BattleFrontier_Lounge7/scripts.inc"]
    costs = {
        name.upper(): cost
        for name, cost in re.findall(r"EventScript_(\w+)::\n\s*setvar VAR_0x8008, (\d+)", lounge)
    }
    for group in (1, 2):
        block = re.search(rf"sBattleFrontier_TutorMoves{group}\[\]\s*=\s*\{{(.*?)\}}", field, re.S)
        if block is None:
            raise ValueError("Missing Frontier tutor table")
        for move in re.findall(r"MOVE_(\w+)", block[1]):
            tutors[move] = dict(
                id=f"TUTOR_{move}",
                repeatable=True,
                cost=f"{costs[move.replace('_', '')]} BP",
                location="BattleFrontier_Lounge7",
                availability="verified; Battle Frontier access required",
                source="data/maps/BattleFrontier_Lounge7/scripts.inc",
            )
    return dict(machines=machines, tutors=tutors)

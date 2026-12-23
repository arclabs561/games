"""Source-based move routes and shared consumables; not a full legality checker."""

from collections import Counter


def _paths(sources, species, seen=()):
    if species in seen or species not in sources:
        return []
    parents = [
        (s, method, param)
        for s, data in sources.items()
        for method, param, target in data.get("evolves", [])
        if target == species
    ]
    paths = [] if parents else [[(species, None, None)]]
    for parent, method, param in parents:
        for path in _paths(sources, parent, (*seen, species)):
            paths.append([*path, (species, method, param)])
    return paths


def _arrival(path, learned):
    level = 1
    conditional = False
    arrival = 1
    for i, (stage, method, param) in enumerate(path):
        if i:
            if method == "EVO_LEVEL":
                level = max(level, arrival + (i > 1), int(param))
            else:
                conditional = True
                if "LEVEL" in method:
                    level += 1
        arrival = level
        level = max(level, learned.get(stage, 1))
    return level, conditional


def routes(sources, inventory, species: str, level: int, moves: list[str]) -> list[dict]:
    """Enumerate prior-stage teaching and delayed evolution within a level cap."""
    result = []
    for move in moves:
        options = []
        for path in _paths(sources, species):
            for stage, _, _ in path:
                data = sources[stage]
                candidates = []
                for learned, name in data.get("levels", []):
                    if name == move:
                        candidates.append(("level", learned, None, False))
                for key in ("machines", "tutors"):
                    if move in data.get(key, []):
                        resource = inventory.get(key, {}).get(move)
                        candidates.append((key, 1, resource, resource is None))
                if move in data.get("eggs", []):
                    candidates.append(("egg", 5, None, True))
                for kind, learned, resource, conditional in candidates:
                    minimum, evolution_condition = _arrival(path, {stage: learned})
                    if minimum > level:
                        continue
                    option = {
                        "kind": kind,
                        "stage": stage,
                        "level": learned,
                        "minimum_level": minimum,
                        "path": path,
                        "resource": resource,
                        "conditional": conditional or evolution_condition,
                        "notes": "Prior-stage moves require teaching before evolution."
                        if stage != species
                        else "Level moves may require the Move Reminder.",
                    }
                    if option not in options:
                        options.append(option)
        direct = any(not option["conditional"] for option in options)
        result.append(
            {
                "move": move,
                "status": "direct" if direct else "conditional" if options else "unavailable",
                "routes": options,
            }
        )
    return result


def _compatible(selected, cap):
    if not selected:
        return True
    paths = [r["path"] for r in selected]
    longest = max(paths, key=len)
    if any(longest[-len(path) :] != path for path in paths):
        return False
    learned = {}
    for route in selected:
        learned[route["stage"]] = max(learned.get(route["stage"], 1), route["level"])
    return _arrival(longest, learned)[0] <= cap


def team_plan(
    sources, inventory, team: list[tuple[str, int, list[str]]], copies: dict | None = None
) -> dict:
    """Find a joint direct route assignment, defaulting scarce resources to one."""
    copies = copies or {}
    members = [
        {
            "species": species,
            "level": level,
            "moves": routes(sources, inventory, species, level, moves),
        }
        for species, level, moves in team
    ]
    jobs = [(i, item) for i, member in enumerate(members) for item in member["moves"]]
    chosen = [[] for _ in team]
    used = Counter()
    allocation = []

    def assign(index):
        if index == len(jobs):
            return True
        member, item = jobs[index]
        for route in item["routes"]:
            if route["conditional"]:
                continue
            resource = route["resource"]
            key = str(resource["id"]) if resource else None
            scarce = resource is not None and not resource.get("repeatable", False)
            if scarce and used[key] >= copies.get(key, 1):
                continue
            chosen[member].append(route)
            if not _compatible(chosen[member], team[member][1]):
                chosen[member].pop()
                continue
            if scarce:
                used[key] += 1
            allocation.append({"member": member, "move": item["move"], "route": route})
            if assign(index + 1):
                return True
            allocation.pop()
            if scarce:
                used[key] -= 1
            chosen[member].pop()
        return False

    feasible = assign(0)
    conflicts = (
        []
        if feasible
        else [
            "No joint direct assignment under the level and copy limits; conditional routes are not counted."
        ]
    )
    return {
        "members": members,
        "resources": dict(+used),
        "allocation": allocation,
        "conflicts": conflicts,
        "feasible": feasible,
        "scope": "Source-based teaching routes only; breeding compatibility, acquisition, trade, events, and full legality are not verified.",
    }

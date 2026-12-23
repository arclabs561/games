"""Build a level-50 teaching catalog from the pinned Emerald source."""

from pathlib import Path

from pokemon.dome import revision
from pokemon.emerald_pool import PRET_COMMIT
from pokemon.move_inventory import inventory
from pokemon.move_metadata import metadata
from pokemon.move_routes import routes
from pokemon.move_sources import load


def gallery(root: Path) -> dict:
    root = Path(root)
    if revision(root) != PRET_COMMIT:
        raise ValueError("Wrong Emerald source revision")
    sources, resources, moves = load(root), inventory(root), metadata(root)
    rows = {}
    resource_index = {}
    for species in sources:
        entries = []
        for move in moves:
            entry = routes(sources, resources, species, 50, [move])[0]
            if entry["status"] != "unavailable":
                for route in entry["routes"]:
                    resource = route.pop("resource")
                    if resource:
                        key = resource["id"]
                        if resource_index.setdefault(key, resource) != resource:
                            raise ValueError(f"Inconsistent teaching resource {key}")
                        route["resource"] = key
                    # The viewer reports stage and level. Full ancestry is in the planner.
                    route.pop("path")
                    route.pop("start")
                    if route["kind"] != "level" and route["stage"] == species:
                        route.pop("notes")
                entries.append(entry)
        rows[species] = entries
    return dict(level=50, source=PRET_COMMIT, species=rows, moves=moves, resources=resource_index)

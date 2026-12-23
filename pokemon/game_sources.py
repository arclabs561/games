"""Fetch pinned community reconstructions of retail games for source inspection."""

import argparse
import json
from pathlib import Path

from pokemon.frontier_setup import checkout

# Verified against public pret HEADs and project READMEs on 2026-12-23.
# These projects are community reconstructions. Gen IV projects describe WIP status.
SOURCES = {
    "pokered": (1, "Red / Blue", "1982c0c7c5fee5ce28c6e3406cca1f4dc6b2b9c7"),
    "pokeyellow": (1, "Yellow", "b452f2ab07185075140061c5084ab866d5e4a794"),
    "pokegold": (2, "Gold / Silver", "c44dc94067075f80e4d890cb06687440c9f34ce0"),
    "pokecrystal": (2, "Crystal", "d3fbbe803e2f899c4edb16090cee2b746ccbf42c"),
    "pokeruby": (3, "Ruby / Sapphire", "5784633ce4ef7ade1a7f2d2d0c288e3d5e6cdd7f"),
    "pokefirered": (3, "FireRed / LeafGreen", "ce6406d8c2eaf46d543c8a2606de0c3cb1951982"),
    "pokeemerald": (3, "Emerald", "6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516"),
    "pokediamond": (4, "Diamond / Pearl", "b623abef1b4dfe204ca50aab42447ac00c134290"),
    "pokeplatinum": (4, "Platinum", "35ab7ed260022c51bf0030a817da33c6abfa971f"),
    "pokeheartgold": (4, "HeartGold / SoulSilver", "da82c9d3c31ead534cc587721d8ab383fc608006"),
}


# Optional research sources. README claims have not been independently reproduced.
OPTIONAL = {
    "aletheia": (
        "Project-Holon/aletheia",
        5,
        "Black / White",
        "0e405aba9e5312903a51c5c81198a2f195c1daa9",
        "README claims complete matching; independently unverified",
    ),
    "pokebw2": (
        "fuddlesworth/pokebw2",
        5,
        "Black 2 / White 2",
        "0d9be105b563c48dbff260a1e8d2e127f91ae35b",
        "WIP; rebuild requires supplied game dumps",
    ),
    "oras-decomp": (
        "lovinitvernon/oras-decomp",
        6,
        "Omega Ruby / Alpha Sapphire 1.4",
        "51df9e8b9acc3289e0a1815899e921b94945334c",
        "WIP matching functions; exact compiler build unresolved",
    ),
    "pokemoon": (
        "gradenGnostic/pokemoon",
        7,
        "Moon Europe 1.0",
        "7a5936eee5d08889d6cc534e6916a86b39fde694",
        "Partial reconstruction; most source-backed functions are semantic nonmatches",
    ),
    "Solstice": (
        "ShiromiyaG/Solstice",
        7,
        "Ultra Sun / Ultra Moon USA 1.2",
        "de99112f4282d2c6199644aeb12161c17918e8ad",
        "WIP matching functions; no playable build",
    ),
}


def catalog():
    core = [
        dict(
            project=key,
            generation=gen,
            games=games,
            commit=commit,
            url=f"https://github.com/pret/{key}.git",
            evidence=f"https://github.com/pret/{key}/blob/{commit}/README.md",
            status="work in progress" if gen == 4 else "retail reconstruction",
        )
        for key, (gen, games, commit) in SOURCES.items()
    ]

    return core + [
        dict(
            project=key,
            generation=gen,
            games=games,
            commit=commit,
            url=f"https://github.com/{repo}.git",
            evidence=f"https://github.com/{repo}/blob/{commit}/README.md",
            status=status,
            optional=True,
        )
        for key, (repo, gen, games, commit, status) in OPTIONAL.items()
    ]


def fetch(root, projects):
    """Download source checkouts and validate existing directories without building."""
    if not projects or any(p not in SOURCES and p not in OPTIONAL for p in projects):
        raise ValueError("Choose catalog project names")
    if len(set(projects)) != len(projects):
        raise ValueError("Repeated project")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for entry in catalog():
        if entry["project"] in projects:
            path = root / entry["project"]
            checkout(path, entry["url"], entry["commit"])
            records.append(dict(entry, path=str(path)))
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, help="External source directory; omit to list pins")
    cli.add_argument(
        "--projects",
        nargs="+",
        choices=sorted(SOURCES.keys() | OPTIONAL.keys()),
        default=list(SOURCES),
    )
    args = cli.parse_args()
    print(json.dumps(fetch(args.root, args.projects) if args.root else catalog(), indent=2))

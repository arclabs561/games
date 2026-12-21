"""Pin PokeAPI Emerald portraits locally. No game artwork is stored in Git."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pokemon.pokedex import forms

REVISION = "d7b009d97244ac1454f6ef44ed808ad5b9f8edab"
BASE = f"https://raw.githubusercontent.com/PokeAPI/sprites/{REVISION}/sprites/pokemon/versions/generation-iii/emerald"
MANIFEST = Path(__file__).with_name("results") / "emerald-art.json"


def fetch(directory, manifest):
    directory.mkdir(parents=True, exist_ok=True)

    def download(entry):
        name, expected = entry
        target = directory / name
        data = (
            target.read_bytes()
            if target.exists()
            else subprocess.check_output(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--max-time",
                    "20",
                    "--retry",
                    "2",
                    f"{BASE}/{name}",
                ],
                timeout=75,
            )
        )
        digest = hashlib.sha256(data).hexdigest()
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or (expected and digest != expected):
            raise ValueError(f"Unexpected portrait {name}")
        if not target.exists():
            with target.open("xb") as f:
                f.write(data)
        return name, digest

    with ThreadPoolExecutor(4) as workers:
        return dict(workers.map(download, manifest.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--record", type=Path, help="Create a new manifest from a pinned Emerald checkout"
    )
    args = parser.parse_args()
    if args.record:
        from pokemon.emerald_pool import pool

        dex = {r["identifier"]: r["ndex"] for r in forms()}
        names = sorted(set(pool(args.record)) | set(pool(args.record, moon="Wigglytuff")))
        files = {dex[n.lower()] + ".png": "" for n in names}
        values = fetch(args.directory, files)
        with MANIFEST.open("x") as out:
            json.dump(values, out, indent=2, sort_keys=True)
            out.write("\n")
    else:
        values = fetch(args.directory, json.loads(MANIFEST.read_text()))
    print(len(values), "verified portraits")

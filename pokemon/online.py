"""Download public records of human Pokémon battles and teams to this computer.

python -m pokemon.online list
python -m pokemon.online fetch replays teams parsed usage pick3
python -m pokemon.online fetch replays --match "Gen 3" --out DIR

Files go to ~/Data/Pokemon/Online, never to the repository, because most of these collections
state no licence. Hugging Face files are pinned to one revision and checked against the
checksum it publishes. A rerun skips finished files and continues partial ones. Replays hold
player names, which `pokemon.online_extract` leaves out.
"""

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

OUT = Path.home() / "Data/Pokemon/Online"
AGENT = {"User-Agent": "battle-data-download/1.0"}
HUB = "https://huggingface.co"
# Repository, revision, files, stated terms, what it is.
SETS = dict(
    replays=(
        "HolidayOugi/pokemon-showdown-replays",
        "b2646c6833265bb0829c2d619112d62be59c6dc1",
        r"\[Gen [1-4]\].*\.parquet",
        "none stated",
        "Showdown battle logs, every singles and doubles format of Generations 1 to 4",
    ),
    teams=(
        "jakegrigsby/metamon-teams",
        "bff785c80a06273faee1c675d368948f5dd65d44",
        r"(competitive|gl_05_26|hl_05_26|modern_replays_v2)/gen[1-4]\w+\.tar\.gz",
        "none stated",
        "Six-Pokémon teams. Those outside `competitive` are partly guessed from replays",
    ),
    parsed=(
        "jakegrigsby/metamon-parsed-replays",
        "f80c25b5fdc7ee9c288419a2e7af284704109b46",
        r"(gen[1-4]\w+|revealed_teams|replay_stats)\.tar\.gz",
        "CC BY-NC 4.0",
        "Human battles rebuilt from each player's side, one state and action per turn",
    ),
    usage=(
        "jakegrigsby/metamon-usage-stats",
        "319b70bb74edd4166e92dfc50bad216cb48b427b",
        r"\w+/gen[1-4]\.tar\.gz",
        "none stated",
        "Monthly shares of moves, items and spreads by player rating",
    ),
    selfplay=(
        "jakegrigsby/metamon-parsed-pile",
        "4f800783dd2078928969f1515ac466af858f0e48",
        r"pac-(base|exploratory)/gen[23]ou\.tar\..*",
        "none stated",
        "Battles between trained networks, part of what Kakuna learned from",
    ),
)
# Formats where each side brings six and picks three, or close to it.
PICK3 = (
    "gen1nc1997", "gen1stadiumou", "gen1petitcup", "gen1pikacup",
    "gen2nc2000", "gen2stadiumou", "gen3hoennstadium",
)  # fmt: skip


def get(url, headers=None, tries=5):
    for k in range(tries):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(url, headers=AGENT | (headers or {})), timeout=60
            )
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 0) or 5 * 2**k)
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(5 * 2**k)


def listing(name, match=""):
    """Files of one collection with sizes and checksums."""
    repo, revision, files, *_ = SETS[name]
    url = f"{HUB}/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000"
    return [
        dict(
            path=f["path"],
            size=f["size"],
            sha256=f["lfs"]["oid"],
            url=f"{HUB}/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(f['path'])}",
        )
        for f in json.load(get(url))
        if f["type"] == "file" and "lfs" in f and re.fullmatch(files, f["path"])
        if re.search(match, f["path"])
    ]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(file, folder):
    """Fetch one file, continuing a partial one. Its name appears only once it is verified."""
    path = folder / file["path"]
    if path.exists() and path.stat().st_size == file["size"]:
        return "kept"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for _ in range(20):
        have = part.stat().st_size if part.exists() else 0
        if have >= file["size"]:
            break
        try:
            with get(file["url"], {"Range": f"bytes={have}-"}) as r:
                # A server that ignores the range sends the file from the start.
                with part.open("ab" if r.status == 206 else "wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
        except (OSError, urllib.error.URLError) as e:
            print("again", file["path"], e, file=sys.stderr, flush=True)
            time.sleep(5)
    if digest(part) != file["sha256"]:
        part.unlink()
        raise ValueError(f"{file['path']} does not match its published checksum")
    part.rename(path)
    return "fetched"


def fetch(name, out, match="", workers=4):
    repo, revision, _, terms, about = SETS[name]
    files, folder = listing(name, match), out / repo.split("/")[1]
    print(name, len(files), "files", f"{sum(f['size'] for f in files) / 1e9:.2f} GB", flush=True)

    def one(f):
        print(download(f, folder), f["path"], flush=True)

    with ThreadPoolExecutor(workers) as threads:
        list(threads.map(one, files))
    if files:
        note = folder / "SOURCE.json"
        old = json.loads(note.read_text())["files"] if note.exists() else []
        kept = {f["path"]: f for f in old} | {f["path"]: f for f in files}
        note.write_text(
            json.dumps(
                dict(
                    source=f"{HUB}/datasets/{repo}",
                    revision=revision,
                    terms=terms,
                    about=about,
                    fetched=str(date.today()),
                    files=sorted(kept.values(), key=lambda f: f["path"]),
                ),
                indent=1,
            )
            + "\n"
        )


def pick3(out, match=""):
    """Every public replay of the small-team formats from Showdown's own site."""
    site, folder = "https://replay.pokemonshowdown.com", out / "Showdown-Small-Team-Logs"
    folder.mkdir(parents=True, exist_ok=True)
    for form in (f for f in PICK3 if re.search(match, f)):
        path, found, before = folder / f"{form}.jsonl", {}, ""
        while True:
            page = json.load(get(f"{site}/search.json?format={form}{before}"))
            found |= {r["id"]: r for r in page}
            if len(page) < 51:
                break
            before = f"&before={page[-1]['uploadtime']}"
            time.sleep(0.5)
        have = {json.loads(x)["id"] for x in path.open()} if path.exists() else set()
        with path.open("a") as f:
            for i in sorted(set(found) - have):
                f.write(json.dumps(json.load(get(f"{site}/{i}.json"))) + "\n")
                f.flush()
                time.sleep(0.3)
        print("pick3", form, len(found), "replays", flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("part", choices=("list", "fetch"))
    a.add_argument("sets", nargs="*", choices=(*SETS, "pick3"))
    a.add_argument("--match", default="", help="only files whose name matches")
    a.add_argument("--out", type=Path, default=OUT)
    a.add_argument("--workers", type=int, default=4)
    q = a.parse_args()
    for name in q.sets or SETS:
        if q.part == "fetch" and name == "pick3":
            pick3(q.out, q.match)
        elif q.part == "fetch":
            fetch(name, q.out, q.match, q.workers)
        elif name in SETS:
            files = listing(name, q.match)
            size = sum(f["size"] for f in files) / 1e9
            print(f"{name:9} {len(files):3} files {size:7.2f} GB  {SETS[name][-1]}")


if __name__ == "__main__":
    main()

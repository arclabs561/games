"""Prepare the signed-in user's private gallery service and verified local mirror."""

import argparse
import json
import plistlib
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from pokemon.gallery_server import digest, snapshot

STORE = Path.home() / "Library/Application Support/EmeraldGallery"
LABEL = "local.emerald.gallery"


def sync(base, store=STORE):
    """Mirror only an explicitly registered publication outside protected Documents."""
    registration = store / "source-path"
    if not registration.exists() or registration.read_text() != str(base.resolve()):
        return False
    receipt = (base / "plot-review/source.json").read_bytes()
    snapshot(base.resolve(), receipt)
    version = digest(receipt)
    folder = store / version
    for name, expected in json.loads(receipt)["outputs"].items():
        content = (base / name).read_bytes()
        if digest(content) != expected:
            raise ValueError("Publication changed while copying")
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or digest(target.read_bytes()) != expected:
            atomic(target, content)
    atomic(folder / "plot-review/source.json", receipt)
    snapshot(folder.resolve(), receipt)
    atomic(store / "current", version.encode())
    return True


def atomic(target, content):
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        f.write(content)
    Path(f.name).replace(target)


def install(base):
    plist = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
    STORE.mkdir(parents=True, exist_ok=True, mode=0o700)
    registration = STORE / "source-path"
    if registration.exists() and registration.read_text() != str(base):
        raise ValueError("Already registered to another gallery")
    atomic(registration, str(base).encode())
    sync(base)
    job = dict(
        Label=LABEL,
        WorkingDirectory=str(Path(__file__).resolve().parents[1]),
        ProgramArguments=[
            sys.executable,
            "-uB",
            "-m",
            "pokemon.gallery_server",
            str(STORE),
            "--mirror",
            "--port",
            "18473",
        ],
        # A reader waits for the matchup response over HTTP. No XPC transaction
        # signals this work to launchd. Practice is limited to one worker.
        ProcessType="Interactive",
        RunAtLoad=True,
        KeepAlive=True,
        ThrottleInterval=10,
        StandardErrorPath=str(STORE / "error.log"),
        StandardOutPath=str(STORE / "service.log"),
    )
    with plist.open("xb") as stream:
        plistlib.dump(job, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    install(parser.parse_args().base.resolve())

"""Verify historical simulator sources without accepting arbitrary live drift."""

import hashlib
import re
import subprocess

from pokemon.overnight import HERE
from pokemon.p55 import digest
from pokemon.scale_audit import verify

# Only files with known later changes may fall back to their recorded Git objects.
HISTORICAL = {"search_player.js", "tournament_worker.js", "p98_report.py", "p98_ops.py", "p102.py"}


def verify_sources(files, revision):
    for name, expected in files.items():
        verify((HERE / name).resolve().is_relative_to(HERE.resolve()), "Path outside study")
        if digest(HERE / name) == expected:
            continue
        verify(name in HISTORICAL and re.fullmatch("[0-9a-f]{40}", revision), "Source drift")
        original = subprocess.check_output(
            ["git", "show", f"{revision}:pokemon/{name}"], cwd=HERE, timeout=15
        )
        verify(hashlib.sha256(original).hexdigest() == expected, "Historical source mismatch")

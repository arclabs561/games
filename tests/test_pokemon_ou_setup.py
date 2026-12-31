"""The Gen 3 OU player's setup has to work for anyone, and only code may be in the repository."""

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PARTS = ["pokemon/ou", "pokemon/outside_player.js", "pokemon/kakuna_server.py"]


def tracked() -> list[Path]:
    names = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "--", *PARTS],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return [p for name in names.splitlines() if (p := ROOT / name).exists()]


def test_only_code_is_in_the_repository():
    files = tracked()
    assert len(files) > 40
    kinds = {".py", ".js", ".sh", ".md", ".txt"}
    assert [p.name for p in files if p.suffix not in kinds] == ["rivals.json"]
    # Teams, weights and results are long. No file of code here is.
    assert not [p.name for p in files if p.stat().st_size > 60_000]


def test_nothing_points_at_one_persons_files_or_accounts():
    # A home folder, the author's data folder, a private dataset, or the start of a common kind of key.
    private = re.compile(
        r"/Users/|/home/\w|~/Data\b|arclabs561|\bhf_[A-Za-z0-9]{20}|\brpa_\w{20}|\bsk-\w{20}|BEGIN \w+ PRIVATE"
    )
    found = [
        f"{p.relative_to(ROOT)}: {line.strip()[:80]}"
        for p in tracked()
        for line in p.read_text().splitlines()
        if private.search(line)
    ]
    assert not found


def test_the_engine_is_not_looked_for_in_a_place_only_we_have(monkeypatch):
    from pokemon.ou import engine

    monkeypatch.delenv("GEN3AI_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="GEN3AI_DIR"):
        engine.root()
    monkeypatch.setenv("GEN3AI_DIR", os.fspath(ROOT / "somewhere"))
    assert engine.root() == ROOT / "somewhere"

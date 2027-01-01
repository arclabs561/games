"""The player is kept in another folder and used from there."""

import os
import subprocess
import sys
from pathlib import Path


def ask(code, **env):
    rest = {k: v for k, v in os.environ.items() if k != "OU_HOME"}
    return subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).parents[1], env=rest | env,
        capture_output=True, text=True,
    )  # fmt: skip


def test_the_player_is_imported_from_its_own_folder(tmp_path):
    (tmp_path / "serve.py").write_text("where = 'elsewhere'")
    found = ask("from pokemon.ou import serve; print(serve.where)", OU_HOME=str(tmp_path))
    assert found.stdout == "elsewhere\n", found.stderr


def test_without_it_the_error_says_what_to_set(tmp_path):
    assert "OU_HOME" in ask("from pokemon.ou import serve").stderr
    assert "does not hold the player" in ask("import pokemon.ou", OU_HOME=str(tmp_path)).stderr

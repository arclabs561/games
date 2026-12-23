"""The bootstrap must preserve existing source and reject local engine changes."""

import subprocess

import pytest

from pokemon.frontier_setup import checkout


def test_checkout_rejects_modified_and_wrong_revision(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init")
    (tmp_path / "engine").write_text("original")
    git("add", "engine")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "fixture")
    commit = git("rev-parse", "HEAD")
    checkout(tmp_path, "", commit)
    with pytest.raises(ValueError, match="Wrong revision"):
        checkout(tmp_path, "", "0" * 40)
    (tmp_path / "engine").write_text("local patch")
    with pytest.raises(ValueError, match="Tracked dependency edits"):
        checkout(tmp_path, "", commit)
    assert (tmp_path / "engine").read_text() == "local patch"

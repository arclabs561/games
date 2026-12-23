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
    with pytest.raises(ValueError, match="Dependency edits"):
        checkout(tmp_path, "", commit)
    assert (tmp_path / "engine").read_text() == "local patch"


def test_untracked_code_and_hidden_edits_rejected(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init")
    (tmp_path / "engine.js").write_text("original")
    git("add", "engine.js")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "fixture")
    commit = git("rev-parse", "HEAD")
    git("update-index", "--assume-unchanged", "engine.js")
    (tmp_path / "engine.js").write_text("modified")
    with pytest.raises(ValueError, match="Hidden index flags"):
        checkout(tmp_path, "", commit)
    git("update-index", "--no-assume-unchanged", "engine.js")
    (tmp_path / "engine.js").write_text("original")
    (tmp_path / "extra.js").write_text("untracked implementation")
    with pytest.raises(ValueError, match="untracked files"):
        checkout(tmp_path, "", commit)
    nested = tmp_path / "nested"
    nested.mkdir()
    with pytest.raises(ValueError, match="checkout root"):
        checkout(nested, "", commit)

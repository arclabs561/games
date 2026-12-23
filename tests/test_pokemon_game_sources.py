import subprocess

import pytest

from pokemon.game_sources import OPTIONAL, SOURCES, catalog, fetch


def test_pins_reject_changed_checkout_before_download(tmp_path):
    path = tmp_path / "pokeemerald"
    path.mkdir()
    subprocess.run(["git", "init", str(path)], check=True, capture_output=True)
    (path / "source").write_text("retained")
    subprocess.run(["git", "-C", str(path), "add", "source"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=t@example.invalid",
            "commit",
            "-m",
            "fixture",
        ],
        check=True,
        capture_output=True,
    )
    with pytest.raises(ValueError, match="Wrong revision"):
        fetch(tmp_path, ["pokeemerald"])
    assert (path / "source").read_text() == "retained"
    with pytest.raises(ValueError, match="Choose"):
        fetch(tmp_path, ["../elsewhere"])
    assert SOURCES["pokeemerald"][2] == "6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516"


def test_optional_research_sources_are_separate_from_defaults():
    rows = {r["project"]: r for r in catalog()}
    assert set(OPTIONAL).isdisjoint(SOURCES)
    assert all(rows[key]["optional"] for key in OPTIONAL)
    assert rows["pokemoon"]["games"] == "Moon Europe 1.0"
    assert rows["Solstice"]["url"] == "https://github.com/ShiromiyaG/Solstice.git"
    assert "unverified" in rows["aletheia"]["status"]

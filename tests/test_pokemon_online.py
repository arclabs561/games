import hashlib

import pytest

from pokemon import online
from pokemon.online_extract import read

START = """|player|p1|Red Name|1|
|player|p2|Blue Name|2|
|teamsize|p1|6
|teamsize|p2|6
|gametype|singles
|gen|2
|start
|switch|p1a: Lax|Snorlax, M|100/100
|switch|p2a: Zap|Zapdos|100/100
|turn|1
"""


def battle(body, end="|win|Red Name"):
    return read(START + body + "\n" + end)


def test_actions_and_what_both_sides_could_see():
    facts, rows = battle(
        "|move|p2a: Zap|Thunder|p1a: Lax\n|-damage|p1a: Lax|60/100 par\n"
        "|switch|p1a: Kong|Steelix, M|100/100\n|turn|2\n"
        "|move|p1a: Kong|Earthquake|p2a: Zap\n|cant|p2a: Zap|slp\n|turn|3"
    )
    assert (1, "p1", "Snorlax", 100, "", "Zapdos", 100, "", 6, 6, "switch", "Steelix") in rows
    assert (2, "p1", "Steelix", 100, "", "Zapdos", 100, "", 6, 6, "move", "Earthquake") in rows
    # A sleeping Pokémon's choice is not in the log, so there is no row for it.
    assert not [r for r in rows if r[:2] == (2, "p2")]
    assert [facts["sides"][s]["result"] for s in ("p1", "p2")] == [1.0, 0.0]
    assert "Red" not in str(facts) and "Kong" not in str(facts)


def test_replacing_a_fainted_pokemon_is_not_a_choice_to_switch():
    _, rows = battle(
        "|move|p2a: Zap|Thunder|p1a: Lax\n|-damage|p1a: Lax|0 fnt\n|faint|p1a: Lax\n"
        "|switch|p1a: Kong|Steelix, M|100/100\n|turn|2\n|move|p1a: Kong|Roar|p2a: Zap"
    )
    assert [r[0] for r in rows if r[1] == "p1"] == [2]
    assert next(r for r in rows if r[:2] == (2, "p1"))[8] == 5


def test_called_moves_and_swapped_items_are_not_part_of_the_set():
    facts, _ = battle(
        "|move|p1a: Lax|Sleep Talk|p1a: Lax\n|move|p1a: Lax|Surf|p2a: Zap|[from]Sleep Talk\n"
        "|move|p2a: Zap|Thief|p1a: Lax\n|-item|p2a: Zap|Leftovers|[from] move: Thief|[of] p1a: Lax\n"
        "|turn|2\n|-heal|p2a: Zap|100/100|[from] item: Leftovers"
    )
    lax, zap = (facts["sides"][s]["mons"][0] for s in ("p1", "p2"))
    assert lax["moves"] == ["Sleep Talk"]
    assert zap["moves"] == ["Thief"] and zap["item"] is None


def test_an_item_or_ability_belongs_to_its_holder():
    facts, _ = battle(
        "|-heal|p1a: Lax|80/100|[from] item: Shell Bell|[of] p2a: Zap\n"
        "|-damage|p1a: Lax|70/100|[from] ability: Rough Skin|[of] p2a: Zap\n"
        "|-immune|p1a: Lax|[from] ability: Levitate|[of] p2a: Zap"
    )
    old, _ = battle("|-status|p2a: Zap|par|[from] ability: Synchronize|[of] p2a: Zap")
    assert [old["sides"][s]["mons"][0]["ability"] for s in ("p1", "p2")] == ["Synchronize", None]
    lax, zap = (facts["sides"][s]["mons"][0] for s in ("p1", "p2"))
    assert (lax["item"], lax["ability"]) == ("Shell Bell", "Levitate")
    assert (zap["item"], zap["ability"]) == (None, "Rough Skin")


def test_a_traced_ability_is_not_its_own():
    facts, _ = battle(
        "|-ability|p1a: Lax|Volt Absorb\n"
        "|-ability|p1a: Lax|Volt Absorb|[from] ability: Trace|[of] p2a: Zap\n"
        "|-heal|p1a: Lax|80/100|[from] ability: Volt Absorb|[of] p2a: Zap"
    )
    assert facts["sides"]["p1"]["mons"][0]["ability"] == "Trace"


def test_logs_we_cannot_score_are_left_out():
    assert battle("|move|p1a: Lax|Rest|p1a: Lax", end="") is None
    assert read(START.replace("singles", "doubles") + "|win|Red Name") is None


def test_a_partial_download_continues_and_a_wrong_one_is_refused(tmp_path):
    data = bytes(range(256)) * 40
    source = tmp_path / "source"
    source.write_bytes(data)
    file = dict(
        path="a/b", size=len(data), sha256=hashlib.sha256(data).hexdigest(), url=source.as_uri()
    )
    # The first part is already here; nothing is left to fetch.
    (tmp_path / "a").mkdir()
    (tmp_path / "a/b.part").write_bytes(data)
    assert online.download(file, tmp_path) == "fetched"
    assert online.download(file, tmp_path) == "kept"
    (tmp_path / "a/b").unlink()
    (tmp_path / "a/b.part").write_bytes(data[:-1] + b"x")
    with pytest.raises(ValueError, match="checksum"):
        online.download(file, tmp_path)
    assert not (tmp_path / "a/b").exists()

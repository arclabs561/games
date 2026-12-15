"""Check the covers in the Pokémon opening against the type chart."""

from pathlib import Path

from pokemon.scoring import TYPES, covers


def test_opening_minimum_covers_match_chart():
    text = (Path(__file__).resolve().parents[1] / "pokemon" / "README.md").read_text()
    smallest = covers(7)
    assert len(smallest) == 10 and not covers(6)
    assert f"hit all {len(TYPES)} single types" in text
    assert "ten sets of seven that work, and no set of six does" in text
    required = set.intersection(*(set(c) for c in smallest))
    assert required == {"fighting", "ground"}
    assert "Fighting and Ground appear in all ten" in text

    example = tuple(sorted(("dark", "electric", "fighting", "flying", "ground", "ice", "poison")))
    assert example in smallest
    assert "Dark, Electric, Fighting, Flying, Ground, Ice and Poison." in text

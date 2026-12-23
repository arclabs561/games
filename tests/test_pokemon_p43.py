import random

import pytest

from pokemon.p43 import summarize, trio


def test_unique_species_even_with_repeated_builds():
    pool = [dict(species=s) for s in ["A", "A", "B", "C"]]
    for seed in range(100):
        result = trio(random.Random(seed), pool)
        assert len({pool[i]["species"] for i in result}) == 3


def test_all_search_seeds_required():
    with pytest.raises(ValueError, match="Missing"):
        summarize([])


def test_recorded_counts_and_summary():
    import json
    from pathlib import Path

    report = json.loads(Path("pokemon/results/p43.json").read_text())
    assert report["games"] == 20 * (8 * 4 * 16 + 2 * 64)
    assert summarize(report["rows"]) == report["summary"]
    for row in report["rows"]:
        assert len(row["team"]) == 3
        assert len({mon["species"] for mon in row["team"]}) == 3
        assert all(len(arm) == 64 for arm in row["outcomes"])

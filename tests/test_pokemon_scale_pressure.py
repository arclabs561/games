import json
from pathlib import Path

from pokemon.scale_pressure import cut


def test_cut_distinguishes_adjacent_ties_from_a_split_group():
    assert cut([15, 15, 14, 14], 2) == (0, 0)
    assert cut([15, 14, 14, 14], 2) == (3, 1)
    assert cut([14] * 64, 32) == (64, 32)
    assert cut([15] * 59 + [0] * 5, 32) == (59, 32)


def test_four_seed_pressure_summary_agrees_with_seed_counts():
    report = json.loads(
        (Path(__file__).parents[1] / "pokemon/results/p11-pressure.json").read_bytes()
    )
    assert report["window"] == [1, 4000]
    for arm, values in report["overall"].items():
        for field in (
            "one_trio",
            "immigrants",
            "immigrants_kept",
            "all_by_shuffle",
            "perfect_overflow",
            "tied_slots",
        ):
            assert values[field] == sum(s["arms"][arm][field] for s in report["seed_reports"])
        assert values["perfect_overflow"] <= values["all_by_shuffle"] <= values["generations"]
        assert values["all_by_shuffle"] * 32 <= values["tied_slots"] <= values["generations"] * 32

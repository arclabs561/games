import copy

import pytest

from pokemon.p61 import ARMS, best, offspring
from pokemon.p61_trace import trace


def completed():
    """Use real P61 offspring records with explicit synthetic outcome counters."""
    history: list[dict] = []
    for stage in range(4):
        rows = []
        for i in range(8):
            row = dict(i=i)
            for arm in ARMS:
                previous = history[-1]["rows"][i][arm] if stage else None
                pop = offspring(i, stage, previous, None)
                for p in pop:
                    p.update(
                        s="WLDC" * 64,
                        stats={
                            "L": {
                                "decisions": 10,
                                "changes_v2": 2,
                                "available_status": 7,
                                "chosen_status": 3,
                                "move_toxic": 3,
                            }
                        },
                    )
                row[arm] = pop
            rows.append(row)
        history.append(dict(stage=stage, rows=rows))
    rows = []
    for i in range(8):
        rows.append(
            dict(
                i=i,
                winners={
                    a: history[-1]["rows"][i][a][best(history[-1]["rows"][i][a])[0]]["genes"]
                    for a in ARMS
                },
                test={k + o: "WLDC" * 128 for o in "GV" for k in [*ARMS, "base"]}
                | {"networkG": "D" * 512},
            )
        )
    return dict(stage=4, rows=rows, history=history)


def test_counts_use_all_population_records_and_do_not_change_input():
    data = completed()
    saved = copy.deepcopy(data)
    report = trace(data)
    assert data == saved
    assert len(report["generations"]) == 8
    g = report["generations"][0]
    assert g["decisions"] == 480 and g["changed_v2_share"] == 0.2
    assert g["categories"]["status"] == {"available": 336, "chosen": 144}
    assert g["outcomes"] == dict.fromkeys("WDLC", 3072)
    assert g["top_moves_in_losses"] == [{"move": "toxic", "choices": 144}]
    assert report["test_outcomes"]["guidedG"] == dict.fromkeys("WDLC", 1024)
    assert len(report["ancestry"]) == 16
    assert [n["generation"] for n in report["ancestry"][0]["nodes"]] == [0, 1, 2, 3]
    assert report["generations"][2]["mutation_assignments"] == 64


def test_gate_prevents_training_only_disclosure():
    with pytest.raises(ValueError, match="completed final"):
        trace({"stage": 3})
    data = completed()
    data["rows"][0]["test"].pop("randomG")
    with pytest.raises(ValueError, match="Test cells"):
        trace(data)


def test_zero_decisions_are_missing_rate_not_zero_rate():
    data = completed()
    for row in data["history"][0]["rows"]:
        for p in row["random"]:
            p["stats"] = {}
    assert trace(data)["generations"][0]["changed_v2_share"] is None


def test_duplicates_and_assignment_noops_have_distinct_denominators():
    data = completed()
    for row in data["history"][0]["rows"]:
        for p in row["random"]:
            p["genes"] = [0] * 10
    for row in data["history"][1]["rows"]:
        for p in row["random"][2:]:
            p["same"] = 2
    report = trace(data)
    assert report["generations"][0]["duplicate_genomes_within_populations"] == 40
    mutated = report["generations"][2]
    assert mutated["mutation_assignments"] == mutated["unchanged_assignments"] == 64
    assert mutated["mutation_noop_children"] == 32


def test_gallery_connects_frozen_programs_to_tower_and_replication():
    from pokemon.p61 import score
    from pokemon.scale_publish import evolution_data

    data = evolution_data()
    assert len(data["trace"]["ancestry"]) == 16
    assert len(data["repeats"]) == 16
    for row, expected in zip(data["repeats"], data["replication"]["per_seed"], strict=True):
        assert score(row["test"]["guided"]) - score(row["test"]["random"]) == expected
    for team in data["tower"]["teams"]:
        for mode in team["modes"].values():
            assert len(mode["lengths"]) == 200
            assert mode["clear35"] == sum(n >= 35 for n in mode["lengths"])
            assert mode["mean"] == sum(mode["lengths"]) / 200

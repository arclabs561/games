"""Distinguish species choices, configuration edits and player changes in counts."""

import json
from copy import deepcopy

import pytest

from pokemon.p74_counts import summarize


def team():
    stats = dict(hp=16, atk=17, def_=18, spa=19, spd=20, spe=21)
    stats["def"] = stats.pop("def_")
    return [
        dict(
            species=n,
            gender="M",
            ability="Torrent",
            nature="Adamant",
            item="",
            level=50,
            happiness=255,
            moves=["Surf", "Earthquake"],
            ivs=stats.copy(),
            evs=dict.fromkeys(stats, 0),
        )
        for n in ("Swampert", "Metagross", "Latios")
    ]


def test_distinguish_each_identity_layer_and_pool_seeds():
    original = team()
    reordered_moves = deepcopy(original)
    reordered_moves[0]["moves"].reverse()
    changed = deepcopy(original)
    changed[0]["ivs"]["hp"] += 1
    program = [["always", "damage"]]
    rows = [
        dict(
            seed=1,
            arm="evolved",
            candidates=[
                dict(team=original, program=None),
                dict(team=reordered_moves, program=None),
                dict(team=original[::-1], program=None),
                dict(team=changed, program=None),
                dict(team=original, program=program),
            ],
        ),
        dict(seed=2, arm="evolved", candidates=[dict(team=original, program=None)]),
    ]
    actual = summarize(rows)["evolved"]
    assert actual["candidate_occurrences"] == 6
    assert actual["seeds"] == 2
    assert actual["unordered_species_trios"] == 1
    assert actual["ordered_species_trios"] == 2
    assert actual["team_builds"] == 3
    assert actual["pokemon_builds"] == 4
    assert actual["player_genomes"] == 2
    assert actual["team_player_pairs"] == 4
    assert actual["builds_by_species"] == {"latios": 1, "metagross": 1, "swampert": 2}
    assert sorted(x["builds"] for x in actual["builds_by_ordered_lineup"]) == [1, 2]
    assert json.loads(json.dumps(actual)) == actual


def test_program_order_is_part_of_genome_and_arms_are_independent():
    a = [["always", "damage"], ["low_hp", "recover"]]
    rows = [
        dict(seed=0, arm="a", candidates=[dict(team=team(), program=p) for p in (a, a[::-1])]),
        dict(seed=0, arm="b", candidates=[dict(team=team(), program=a)]),
        dict(seed=0, arm="empty", candidates=[]),
    ]
    actual = summarize(rows)
    assert actual["a"]["player_genomes"] == actual["a"]["team_player_pairs"] == 2
    assert actual["b"]["team_builds"] == 1
    assert actual["empty"]["candidate_occurrences"] == actual["empty"]["team_builds"] == 0
    assert summarize([]) == {}


def test_wrong_roster_size_rejected():
    with pytest.raises(ValueError, match="three"):
        summarize([dict(seed=0, arm="a", candidates=[dict(team=team()[:2], program=None)])])

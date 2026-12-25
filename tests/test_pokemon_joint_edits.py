"""Player edits preserve recorded rosters and reach the existing battle evaluator."""

import json
import random
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from pokemon.joint_edits import NoPlayerEditError, battle_identity, mutate_player, paired_players
from pokemon.p42 import ACTION, WHEN
from pokemon.p74 import evaluate
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


def recorded():
    study = json.loads(Path("pokemon/results/p76.json").read_text())
    return dict(deepcopy(study["finalists"][0]), program=None, states=[None] * 3)


def test_program_and_every_ordered_build_field_affect_identity():
    parent = recorded()
    key = battle_identity(parent)
    metadata = dict(parent, mean=-99, program=[])
    assert battle_identity(metadata) == key
    for field, value in (
        ("level", 49),
        ("gender", "M"),
        ("nature", "Hardy"),
        ("ability", "Intimidate"),
        ("item", "Lum Berry"),
        ("happiness", 0),
        ("species", "Pikachu"),
    ):
        changed = deepcopy(parent)
        changed["team"][0][field] = value
        assert battle_identity(changed) != key
    for kind in ("ivs", "evs"):
        changed = deepcopy(parent)
        changed["team"][0][kind]["hp"] += 1
        assert battle_identity(changed) != key
    for scope in ("member", "moves", "program"):
        changed = deepcopy(parent)
        if scope == "member":
            changed["team"].reverse()
        elif scope == "moves":
            changed["team"][0]["moves"].reverse()
        else:
            changed["program"] = [["always", "reflect"]]
        assert battle_identity(changed) != key
    a = dict(parent, program=[["healthy", "reflect"], ["always", "damage"]])
    assert battle_identity(a) != battle_identity(dict(a, program=a["program"][::-1]))


def test_mutation_accepts_existing_roster_with_new_program_and_is_reproducible():
    parent = recorded()
    original = deepcopy(parent)
    first, second = [], []
    for output in (first, second):
        seen = {battle_identity(parent)}
        rng = random.Random(74)
        current = parent
        for _ in range(100):
            child = mutate_player(current, rng, seen)
            assert child["op"] == "player" and child["slot"] is None
            assert child["team"] == parent["team"] and child["stats"] == parent["stats"]
            assert child["states"] == parent["states"]
            assert not {"mean", "test", "lineage", "parents", "id"} & child.keys()
            assert child["program"] != current["program"]
            assert len(child["program"] or []) <= 3
            output.append(child)
            current = child
        assert len(seen) == 101
    assert first == second and parent == original
    first[0]["team"][0]["ivs"]["hp"] += 1
    assert parent == original and second[0]["team"] == original["team"]


def test_exhausted_neighborhood_does_not_change_seen_or_parent():
    parent = recorded()
    seen = {battle_identity(parent)} | {
        battle_identity(dict(parent, program=[[when, action]]))
        for when in WHEN
        for action in ACTION
    }
    initial = deepcopy((parent, seen))
    with pytest.raises(NoPlayerEditError, match="budget"):
        mutate_player(parent, random.Random(4), seen, max_attempts=84)
    assert (parent, seen) == initial


def test_paired_entries_are_independent_and_drop_old_scores():
    parent = recorded()
    before = deepcopy(parent)
    rules = [["opening", "reflect"], ["always", "damage"]]
    a, b = paired_players(parent, rules)
    assert a["team"] == b["team"] == parent["team"]
    assert a["program"] is None and b["program"] == rules
    assert set(a) == set(b) == {"team", "program", "stats", "states"}
    b["team"][0]["moves"].reverse()
    b["program"][0][1] = "setup"
    assert a["team"] == parent["team"] and parent == before
    assert rules[0][1] == "reflect"
    with pytest.raises(ValueError, match="different"):
        paired_players(parent, [])


@pytest.mark.parametrize(
    "rules",
    ["damage", [["always", "arbitrary_js"]], [["unknown", "damage"]], [["always", "damage"]] * 4],
)
def test_rejects_programs_outside_p74_grammar(rules):
    with pytest.raises(ValueError):
        paired_players(recorded(), rules)


@pytest.mark.skipif(
    not SHOWDOWN_ROOT.exists() or not EMERALD_ROOT.exists(), reason="Pinned engine required"
)
def test_existing_evaluator_keeps_both_players_on_shared_real_schedules():
    from pokemon.emerald_probe import schedule
    from pokemon.emerald_streak import Streak

    parent = recorded()
    entries = paired_players(parent, [["always", "damage"]])
    panels = [schedule(Streak(EMERALD_ROOT), "joint-edits-integration", 70, True)]
    with subprocess.Popen(
        ["node", "pokemon/emerald_worker.js", str(SHOWDOWN_ROOT), str(EMERALD_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as worker:
        scores, counts = evaluate(worker, panels, list(entries))
        repeated, again = evaluate(worker, panels, [*entries, entries[0]])
    assert counts["starts"] == counts["requested"] == 2
    assert len(scores) == 2 and all(len(row) == 1 for row in scores)
    assert repeated == [*scores, scores[0]]
    assert again["starts"] == 2 and again["requested"] == 3
    assert entries[0]["team"] == entries[1]["team"] == parent["team"]

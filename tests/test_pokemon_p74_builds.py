"""Cross-species inheritance preserves member identity and parent immutability."""

import json
import random
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from pokemon.p69_analysis import identity
from pokemon.p74_builds import OpenRefinement


def sampler():
    records = json.loads(Path("pokemon/results/p71.json").read_text())["rows"]
    presets = {m["species"]: m for row in records for m in row["builds"][0]["team"]}

    class TestSampler(OpenRefinement):
        def accepted(self, team):
            return len({m["species"] for m in team}) == 3

        def stats(self, team):
            return [m["ivs"].copy() for m in team]

        def specimen(self, r, n):
            m = self.presets[n]
            return {k: deepcopy(m[k]) for k in ("nature", "gender", "ability", "ivs")}, None

    s = cast(Any, TestSampler.__new__(TestSampler))
    s.presets = presets
    s.pool = SimpleNamespace(
        moves={n: m["moves"] + ["Protect", "Rest"] for n, m in presets.items()}
    )
    s.rejected = Counter()
    return s, deepcopy(records[0]["builds"][0]), deepcopy(records[1]["builds"][0])


def test_open_children_are_distinct_reproducible_and_do_not_modify_parents():
    s, a, b = sampler()
    initial = deepcopy((a, b, s.presets))
    seen = {identity(a["team"]), identity(b["team"])}
    first = []
    rng = random.Random(74)
    for _ in range(120):
        child = s.child(rng, a, b, seen, open_species=True)
        first.append(child)
        assert {v for j, m in enumerate(child["inherited"]) if j != child["slot"] for v in m} == {
            0,
            1,
        }
        assert len({m["species"] for m in child["team"]}) == 3
        assert all(len(set(mask)) == 1 for mask in child["inherited"])
        for j, mon in enumerate(child["team"]):
            if child["op"] == "species" and j == child["slot"]:
                parent = (a, b)[child["inherited"][j][0]]["team"][j]
                assert mon["item"] == parent["item"]
                assert mon == dict(s.presets[mon["species"]], item=parent["item"])
            else:
                source_slot = child["order"][j] if child["order"] else j
                parent = (a, b)[child["inherited"][source_slot][0]]["team"][source_slot]
                assert mon["species"] == parent["species"]
    assert len(seen) == 122
    assert {c["op"] for c in first} >= {"lead", "species", "move", "training"}
    assert (a, b, s.presets) == initial
    second = []
    rng = random.Random(74)
    seen = {identity(a["team"]), identity(b["team"])}
    for _ in range(120):
        second.append(s.child(rng, a, b, seen, open_species=True))
    assert first == second


def test_fixed_mode_rejects_different_lineups_and_keeps_matching_species():
    s, a, b = sampler()
    with pytest.raises(ValueError, match="ordered lineup"):
        s.child(random.Random(1), a, b, set(), open_species=False)
    child = s.child(random.Random(1), a, a, {identity(a["team"])}, open_species=False)
    assert [m["species"] for m in child["team"]] == [m["species"] for m in a["team"]]
    assert identity(child["team"]) != identity(a["team"])


def test_cyclic_leads_align_before_mating():
    s, a, _ = sampler()
    b = deepcopy(a)
    for k in ("team", "states"):
        b[k] = [a[k][2], a[k][0], a[k][1]]
    child = s.child(
        random.Random(4), a, b, {identity(a["team"]), identity(b["team"])}, open_species=True
    )
    assert child["second_slots"] == [1, 2, 0]
    assert len(set(m["species"] for m in child["team"])) == 3

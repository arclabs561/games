"""Finite coverage checks using whole members from the published P101 record."""

import itertools
import json
from copy import deepcopy
from pathlib import Path

import pytest

from pokemon.p69_analysis import identity
from pokemon.p74_builds import NoCrossError
from pokemon.p76_analysis import contributions
from pokemon.p105 import children, keysets, mappings, sample


def donors():
    data = json.loads((Path(__file__).parents[1] / "pokemon/results/p101.json").read_text())
    entries = next(r["entries"] for r in data["rows"] if r["arm"] == "refined")
    for a, b in itertools.combinations(entries, 2):
        if len({m["species"] for p in (a, b) for m in p["team"]}) == 6:
            a, b = deepcopy(a), deepcopy(b)
            # Remove item conflicts to isolate the representation's finite support.
            for p in (a, b):
                for m in p["team"]:
                    m["item"] = ""
            return a, b
    raise AssertionError("No disjoint published donors")


def test_all_unordered_subsets_and_provenance():
    a, b = donors()
    baseline = children(a, b, lambda _: True, expanded=False)
    expanded = children(a, b, lambda _: True)
    observed = keysets(expanded)
    oracle = {
        tuple(sorted(identity(list(team))))
        for team in itertools.combinations(a["team"] + b["team"], 3)
    }
    oracle -= {tuple(sorted(identity(p["team"]))) for p in (a, b)}
    assert len(oracle) == 18
    assert observed["unordered"] == oracle
    assert len(keysets(baseline)["unordered"]) == 6
    assert keysets(baseline)["ordered"] < observed["ordered"]
    assert len(expanded) == len(observed["ordered"])
    assert all(contributions(c, [a, b]) == [0, 1] for c in expanded)


def test_shared_species_stays_aligned_and_clones_rejected():
    a, b = donors()
    b["team"][2] = deepcopy(a["team"][0])
    maps = mappings(a, b)
    assert len(maps) == 2
    assert all(m[0] == 2 for m in maps)
    assert children(a, a, lambda _: True) == []
    for c in children(a, b, lambda _: True):
        assert len({m["species"] for m in c["team"]}) == 3
        assert identity(c["team"]) not in (identity(a["team"]), identity(b["team"]))


def test_gate_and_item_conflicts():
    a, b = donors()
    assert children(a, b, lambda _: False) == []
    for p in (a, b):
        for m in p["team"]:
            m["item"] = "Leftovers"
    assert children(a, b, lambda _: True) == []
    with pytest.raises(NoCrossError):
        sample(None, a, b, lambda _: True)


def test_sampler_chooses_unique_support_not_mapping_paths():
    a, b = donors()
    options = children(a, b, lambda _: True)

    class SelectIndex:
        def __init__(self, index):
            self.index = index

        def choice(self, population):
            assert len(population) == len({identity(c["team"]) for c in population})
            return population[self.index]

    selected = {
        identity(sample(SelectIndex(i), a, b, lambda _: True)["team"]) for i in range(len(options))
    }
    assert selected == keysets(options)["ordered"]

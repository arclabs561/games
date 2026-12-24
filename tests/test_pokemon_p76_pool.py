"""Every declared solo species gets an independently validated starting setup."""

import subprocess

import pytest

from pokemon.overnight import Box
from pokemon.p74_builds import OpenRefinement
from pokemon.p76_pool import prepare
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


@pytest.mark.skipif(
    not SHOWDOWN_ROOT.exists() or not EMERALD_ROOT.exists(), reason="Pinned engine required"
)
def test_all_solo_presets_are_valid_and_include_omitted_species():
    with subprocess.Popen(
        ["node", "pokemon/p18_validate.js", str(SHOWDOWN_ROOT), str(EMERALD_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        box = Box(EMERALD_ROOT)
        sampler = OpenRefinement(EMERALD_ROOT, proc, box.names)
        presets = prepare(sampler, EMERALD_ROOT)
        assert len(presets) == 209
        assert set(presets) == set(box.names)
        assert {"Breloom", "Cascoon", "Magikarp", "Salamence"} <= presets.keys()
        assert all(m["level"] == 50 and m["item"] == "" for m in presets.values())
        assert all(sum(m["evs"].values()) <= 510 for m in presets.values())
        assert all(set(m["moves"]) <= set(sampler.pool.moves[n]) for n, m in presets.items())
        assert sampler.rejected == {}


@pytest.mark.skipif(
    not SHOWDOWN_ROOT.exists() or not EMERALD_ROOT.exists(), reason="Pinned engine required"
)
def test_only_mating_can_inherit_a_second_species_line():
    from copy import deepcopy

    from pokemon.p76 import advance, founders

    with subprocess.Popen(
        ["node", "pokemon/p18_validate.js", str(SHOWDOWN_ROOT), str(EMERALD_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        sampler = OpenRefinement(EMERALD_ROOT, proc, Box(EMERALD_ROOT).names)
        sampler.presets = prepare(sampler, EMERALD_ROOT)
        start = founders(sampler, 777)
        assert len({tuple(sorted(m["species"] for m in b["team"])) for b in start}) == 64
        for arm in ("mate", "clone"):
            pop = deepcopy(start)
            ids = advance(
                dict(
                    candidates=pop,
                    seed=777,
                    arm=arm,
                    rounds=[dict(ids=list(range(64)), scores={str(i): [i, 0] for i in range(64)})],
                ),
                sampler,
            )
            assert ids[:4] == [63, 62, 61, 60] and len(set(ids)) == 64

            def names(b):
                return {m["species"] for m in b["team"]}

            mixed = 0
            for b in pop[64:]:
                first = names(start[b["parents"][0]])
                if arm == "clone":
                    assert len(b["parents"]) == 1
                    assert len(names(b) - first) == int(b["op"] == "species")
                else:
                    second = names(start[b["parents"][1]])
                    mixed += bool(names(b) & (second - first) and names(b) & (first - second))
            if arm == "mate":
                assert mixed > 0

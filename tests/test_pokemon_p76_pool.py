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

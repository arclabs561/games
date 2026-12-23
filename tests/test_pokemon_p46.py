import json
import random
import subprocess
from pathlib import Path

import pytest

from pokemon.p46 import legal, summarize, trio
from tests.frontier_paths import SHOWDOWN_ROOT


def test_clauses_apply_to_mutations_and_initial_draws():
    pool = [
        dict(species=s, item=i)
        for s, i in [("A", "Leftovers"), ("B", "Leftovers"), ("C", ""), ("D", ""), ("A", "")]
    ]
    assert not legal([0, 1, 2], pool)
    assert not legal([0, 2, 4], pool)
    assert legal([0, 2, 3], pool)
    for seed in range(100):
        assert legal(trio(random.Random(seed), pool), pool)


def test_summary_requires_every_search_seed():
    with pytest.raises(ValueError, match="Missing"):
        summarize([])


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned simulator")
def test_uniform_iv_words_and_coupled_dvs():
    code = r"""
const assert=require('node:assert/strict'),m=require('./pokemon/p46.js');
for(let value=0;value<65536;value++){
 const iv=m.specimenIVs(3,()=>value);assert.equal(iv.atk,value%32);
 const dv=m.specimenIVs(2,()=>value);assert.equal(dv.atk,2*(value%16));
 assert.equal(dv.spd,dv.spa);assert.equal(dv.hp,(value&1)?30:0);
}
"""
    subprocess.run(["node", "-e", code, "p46", str(SHOWDOWN_ROOT)], check=True)


def test_recorded_budget_and_selected_teams():
    report = json.loads(Path("pokemon/results/p46.json").read_text())
    assert report["games"] == 20 * (32 * 16 * 2 + 64 * 3)
    assert summarize(report["rows"]) == report["summary"]
    for row in report["rows"]:
        assert len(row["random_scores"]) == 32
        assert all(len(arm) == 64 for arm in row["outcomes"])
        for team in row["teams"].values():
            assert legal([0, 1, 2], team)
        s = row["random_scores"]
        c = row["random_candidates"]
        best = min(range(32), key=lambda i: (-s[i], tuple(c[i])))
        assert row["teams"]["random"] == [row["pool"][i] for i in c[best]]

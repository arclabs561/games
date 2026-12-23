"""Revealed ability checks through the interpreter's actual script commands."""

import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


@pytest.mark.skipif(
    not EMERALD_ROOT.exists() or not SHOWDOWN_ROOT.exists(), reason="Pinned engines required"
)
def test_revealed_ability_and_switch_reset():
    script = r"""
const assert=require("node:assert/strict");
const {Battle}=require(process.argv[1]);
const ai=require(process.argv[2]), tables=ai.load(process.argv[3]);
const mon=(species,ability)=>({species,ability,moves:["Tackle"],level:50});
const b=new Battle({formatid:"gen3customgame",seed:[1,2,3,4],
p1:{name:"player",team:[mon("Gardevoir","Synchronize")]},
p2:{name:"trainer",team:[mon("Snorlax","Immunity")]}});
try {
  // A tiny diagnostic script isolates the cartridge get_ability instruction.
  tables.labels={AI_CheckBadMove:0,AI_TryToFaint:5,AI_CheckViability:5,known:3};
  tables.ops=[["get_ability",["AI_TARGET"]],["if_equal",["ABILITY_SYNCHRONIZE","known"]],
    ["end",[]],["score",["7"]],["end",[]],["end",[]]];
  const score=(remember)=>ai.scores(tables,b.p2,()=>0,{remember})[0];
  // With no announcement the ordinary two-ability guess picks Trace.
  assert.equal(score(true),100);
  b.add("-ability",b.p1.active[0],"Synchronize");
  assert.equal(score(true),107);
  assert.equal(score(false),100);
  b.add("switch",b.p1.active[0],"Gardevoir, L50","100/100");
  assert.equal(score(true),100);
  // An announcement by the trainer cannot reveal the opponent's ability.
  b.add("-ability",b.p2.active[0],"Synchronize");
  assert.equal(score(true),100);
} finally { b.destroy(); }
"""
    subprocess.run(
        [
            "node",
            "-e",
            script,
            str(SHOWDOWN_ROOT),
            str(Path("pokemon/emerald_script.js").resolve()),
            str(EMERALD_ROOT),
        ],
        check=True,
    )

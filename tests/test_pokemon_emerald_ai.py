"""Bounded policy checks against the pinned Gen III engine."""

import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT

SIM = SHOWDOWN_ROOT
HERE = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown unavailable")
def test_policy_handles_immunity_switching_and_fainting():
    script = r"""
const assert=require("node:assert/strict");
const {Battle,Dex}=require(process.argv[1]);
const ai=require(process.argv[2]);
const set=(species,moves,ability)=>({species,moves,ability,level:50});
const battle=new Battle({formatid:"gen3customgame",seed:[1,2,3,4],
p1:{name:"one",team:[set("Blissey",["Tackle","Flamethrower"],"Natural Cure"),set("Charizard",["Flamethrower"],"Blaze")]},
p2:{name:"two",team:[set("Shedinja",["Shadow Ball"],"Wonder Guard")]}});
const side=battle.sides[0],foe=side.foe.active[0],dex=Dex.mod("gen3");
assert.equal(ai.effectiveness(dex,dex.moves.get("tackle"),foe),0);
assert.equal(ai.choose(side,()=>0,200),"move 2");
side.active[0].volatiles.perishsong={duration:1};
assert.equal(ai.choose(side,()=>0,200),"switch 2");
side.active[0].trapped=true;
side.activeRequest.active[0].maybeTrapped=true;
assert.equal(ai.choose(side,()=>0,200),"move 2");
assert.equal(side.choose("move 2"),true);
side.active[0].trapped=false;
delete side.active[0].volatiles.perishsong;
side.activeRequest.active[0].trapped=true;
assert.equal(ai.choose(side,()=>0,200),"move 2");
side.activeRequest={wait:true};
assert.equal(ai.choose(side,()=>0,200),null);
battle.destroy();
"""
    subprocess.run(
        ["node", "-e", script, str(SIM), str(HERE / "pokemon/emerald_ai.js")], check=True
    )

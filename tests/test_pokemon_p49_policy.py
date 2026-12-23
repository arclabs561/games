import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned simulator")
def test_observed_screen_recovery_and_legal_lock():
    code = r"""
const assert=require("node:assert/strict"),{Battle}=require(process.argv[1]),policy=require(process.argv[2]);
const b=new Battle({formatid:"gen3customgame",seed:[1,2,3,4],
p1:{team:[{species:"Blissey",moves:["Reflect","Soft-Boiled","Seismic Toss","Toxic"],level:100},{species:"Gengar",moves:["Psychic"],level:100}]},
p2:{team:[{species:"Magikarp",moves:["Tackle"],level:100}]}});
try{
 b.makeChoices("move 3","move 1");
 b.p2.active[0].hp=b.p2.active[0].maxhp;
 assert.equal(policy.choose(b.p1),"move 1");
 b.p2.active[0].storedStats.atk=9999;
 assert.equal(policy.choose(b.p1),"move 1");
 b.p1.active[0].hp=Math.floor(b.p1.active[0].maxhp/2);
 assert.equal(policy.choose(b.p1),"move 2");
 b.p1.activeRequest.active[0].moves=[{id:"recharge",pp:0}];
 assert.equal(policy.choose(b.p1),"move 1");
}finally{b.destroy()}
"""
    subprocess.run(
        ["node", "-e", code, str(SHOWDOWN_ROOT), str(Path("pokemon/p49_policy.js").resolve())],
        check=True,
    )

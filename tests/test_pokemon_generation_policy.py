import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned simulator")
def test_categories_stats_and_requests():
    code = r"""
const assert=require("node:assert/strict");
const {Battle}=require(process.argv[1]),policy=require(process.argv[2]);
for(let gen=1;gen<=9;gen++){
 const set={species:"Gyarados",level:100,moves:["Bite","Hydro Pump","Hyper Beam","Leer"],ability:gen>=3?"Intimidate":"",evs:{atk:252},ivs:{atk:20,spa:10}};
 const b=new Battle({formatid:"gen"+gen+"customgame",seed:[1,2,3,4],p1:{team:[structuredClone(set)]},p2:{team:[{species:"Blissey",moves:["Soft-Boiled","Seismic Toss"],level:100}]}});
 try{
 if(b.p1.activeRequest.teamPreview){b.makeChoices("team 1","team 1")}
 for(const [id,early,late] of [["bite","Special","Physical"],["shadowball","Physical","Special"],["mudslap","Physical","Special"]]){
  if(gen===1)continue;
  assert.equal(policy.resolved(b.p1,b.dex.moves.get(id)).category,gen<=3?early:late);
 }
 const before=policy.score(b.p1,b.dex.moves.get("hyperbeam"));
 const old=b.p2.active[0].storedStats.def;
 b.p2.active[0].storedStats.def=999;
 assert.equal(policy.score(b.p1,b.dex.moves.get("hyperbeam")),before);
 b.p2.active[0].storedStats.def=old;
 assert.match(policy.choose(b.p1),/^move [1-4]$/);
 b.p1.activeRequest.active[0].moves=[{id:"recharge",pp:0}];
 assert.equal(policy.choose(b.p1),"move 1");
 }finally{b.destroy()}
}
"""
    subprocess.run(
        [
            "node",
            "-e",
            code,
            str(SHOWDOWN_ROOT),
            str(Path("pokemon/generation_policy.js").resolve()),
        ],
        check=True,
    )

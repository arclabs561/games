import json
import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Pinned Showdown required")


def test_adaptive_search_budget_replay_and_live_state():
    script = r"""
const assert=require('node:assert/strict');
const engine=require(process.argv[1]);
const {createOracle,actions}=require('./pokemon/adaptive_oracle');
const oracle=createOracle(engine);
const mon=(species,moves)=>({species,level:100,moves});
const b=new engine.Battle({formatid:'gen3customgame',seed:[1,2,3,4],
  p1:{name:'p1',team:[mon('Starmie',['Surf','Thunderbolt']),mon('Snorlax',['Strength'])]},
  p2:{name:'p2',team:[mon('Golem',['Earthquake']),mon('Gyarados',['Surf'])]}});
try {
 const opts={nodeBudget:12,maxDepth:1,samples:2,searchSeed:'fixture',fallback:'move 1'};
 const before=JSON.stringify(b.toJSON());
 const shallow=oracle.search(b,opts);
 assert.equal(shallow.nodes,12);assert.equal(shallow.completedDepth,1);
 assert.equal(JSON.stringify(b.toJSON()),before);
 assert.deepEqual(oracle.search(b,opts),shallow);
 const partial=oracle.search(b,{...opts,maxDepth:2,nodeBudget:13});
 assert.equal(partial.nodes,13);assert.equal(partial.completedDepth,1);
 assert.deepEqual(partial.matrix,shallow.matrix);assert.equal(partial.choice,shallow.choice);
 const tiny=oracle.search(b,{...opts,nodeBudget:1});
 assert.equal(tiny.completedDepth,0);assert.equal(tiny.choice,'move 1');assert.equal(tiny.matrix,null);
 assert.equal(JSON.stringify(b.toJSON()),before);
 b.prng=new engine.PRNG([9,8,7,6]);
 assert.deepEqual(oracle.search(b,opts),shallow);
 assert.throws(()=>oracle.search(b,{...opts,nodeBudget:undefined}));
 assert.throws(()=>oracle.search(b,{...opts,fallback:'switch 9'}));
 // Force Golem to faint through a real engine turn, producing replacement + wait.
 b.makeChoices('move 1','move 1');
 assert.ok(b.p2.activeRequest.forceSwitch.some(Boolean));
 assert.deepEqual(actions(b.p1),['']);
 assert.deepEqual(actions(b.p2),['switch 2']);
 const forcedBefore=JSON.stringify(b.toJSON());
 const forced=oracle.search(b,{...opts,nodeBudget:10,fallback:''});
 assert.equal(forced.completedDepth,1);assert.equal(forced.choice,'');
 assert.equal(JSON.stringify(b.toJSON()),forcedBefore);
 // Mirror the sides to exercise the player's forced replacement.
   const m=new engine.Battle({formatid:'gen3customgame',seed:[1,2,3,4],
    p1:{name:'p1',team:[mon('Golem',['Earthquake']),mon('Gyarados',['Surf'])]},
    p2:{name:'p2',team:[mon('Starmie',['Surf']),mon('Snorlax',['Strength'])]}});
   try {
    m.makeChoices('move 1','move 1');
    assert.deepEqual(actions(m.p1),['switch 2']);
    const snap=JSON.stringify(m.toJSON());
    const result=oracle.search(m,{...opts,nodeBudget:10,fallback:'switch 2'});
    assert.equal(result.choice,'switch 2');
    assert.equal(JSON.stringify(m.toJSON()),snap);
   } finally {m.destroy();}
 console.log(JSON.stringify({shallow:shallow.nodes,forced:forced.nodes}));
} finally {b.destroy();}
"""
    proc = subprocess.run(
        ["node", "-e", script, str(SHOWDOWN_ROOT)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert json.loads(proc.stdout) == {"shallow": 12, "forced": 2}

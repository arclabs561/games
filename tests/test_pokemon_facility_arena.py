import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned Showdown")
def test_judgments_and_ordered_replacements():
    subprocess.run(
        [
            "node",
            "-e",
            r"""
const assert=require('node:assert/strict');
const {Battle}=require(process.argv[1]);const arena=require(process.argv[2]);
assert.deepEqual(arena.verdict([2,0],[0,2],[20,100],[10,60]).total,[2,4]);
const team=['Magikarp','Feebas','Hoppip'].map(species=>({species,moves:['Splash'],level:50}));
const r=arena.run(Battle,{team,rival:team,trainer:1,seed:[1,2,3,4],aiSeed:1});
assert.equal(r.capped,false);assert.equal(r.judgments.length,3);
assert.deepEqual(r.judgments.map(j=>j.total),[[3,3],[3,3],[3,3]]);
assert.deepEqual(r.commands.filter(c=>c[0].startsWith('switch')), [['switch 2','switch 2'],['switch 3','switch 3']]);
assert.equal(r.commands.filter(c=>c[0].startsWith('move')).length,9);
class Sleeping extends Battle {
  start(){super.start();this.p1.active[0].setStatus('slp');this.p1.active[0].statusState.time=8;}
}
const sleeper=[{species:'Blissey',moves:['Pound'],level:50}];
const passive=[{species:'Snorlax',moves:['Splash'],level:50}];
const sleep=arena.run(Sleeping,{team:sleeper,rival:passive,trainer:1,seed:[1,2,3,4],aiSeed:1});
assert.equal(sleep.log.filter(l=>l.startsWith('|cant|p1')).length,3);
assert.equal(sleep.log.filter(l=>l.startsWith('|move|p1')).length,0);
assert.deepEqual(sleep.judgments[0].mind,[3,0]);
""",
            str(SHOWDOWN_ROOT),
            str(Path(__file__).parents[1] / "pokemon/facility_arena.js"),
        ],
        check=True,
    )

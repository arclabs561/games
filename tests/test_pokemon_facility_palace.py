import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT

pytestmark = pytest.mark.skipif(
    not EMERALD_ROOT.exists() or not SHOWDOWN_ROOT.exists(), reason="Battle dependencies required"
)


def test_palace_tables_temperament_and_real_battle():
    script = r"""
const assert=require('node:assert/strict');
const {Battle}=require(process.argv[1]);
const p=require(process.argv[2]),root=process.argv[3],tables=p.load(root);
assert.deepEqual(tables.natures.brave,[70,15,32,60]);
assert.equal(tables.groups.recover,1);
assert.equal(tables.groups.toxic,2);
assert.equal(tables.groups.thunderbolt,0);
const mon={species:'Snorlax',moves:['Tackle','Rest','Toxic'],ability:'Thick Fat',nature:'Brave',level:50};
const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],p1:{name:'p1',team:[mon]},p2:{name:'p2',team:[mon]}});
const low=new WeakSet();
assert.equal(p.select(tables,b.p1,()=>0.5,low).group,0);
b.p1.active[0].hp=Math.floor(b.p1.active[0].maxhp/2);
assert.equal(p.select(tables,b.p1,()=>0.5,low).group,1);
b.p1.active[0].hp=b.p1.active[0].maxhp;
assert.equal(p.select(tables,b.p1,()=>0.5,low).group,1);
b.destroy();
const attacker={...mon,moves:['Tackle'],nature:'Hardy'};
const game={root,team:[attacker],rival:[attacker],seed:[1,2,3,4],aiSeed:41};
const first=p.run(Battle,game),again=p.run(Battle,game);
assert.deepEqual(first,again);
assert.equal(first.capped,false);
assert.ok(first.log.some(v=>v.includes('|cant|')&&v.includes('Palace')));
assert.ok(first.decisions.some(pair=>pair.some(c=>c.unable)));
assert.ok(first.commands.length>0);
"""
    subprocess.run(
        [
            "node",
            "-e",
            script,
            str(SHOWDOWN_ROOT),
            str(Path(__file__).resolve().parents[1] / "pokemon/facility_palace.js"),
            str(EMERALD_ROOT),
        ],
        check=True,
        timeout=30,
    )

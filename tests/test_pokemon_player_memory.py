import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned Showdown")
def test_public_attack_memory_survives_status_and_switches():
    script = r"""
const assert=require('node:assert/strict');
const {Battle}=require(process.argv[1]);
const p=require('./pokemon/emerald_player');
const team=[{species:'Snorlax',ability:'Immunity',moves:['Protect'],level:50}];
const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],p1:{name:'a',team},
p2:{name:'b',team:[{species:'Alakazam',ability:'Synchronize',moves:['Ice Punch','Recover'],level:50},
{species:'Blissey',ability:'Natural Cure',moves:['Soft-Boiled'],level:50}]}});
const names=()=>p.revealedAttacks(b.p1).map(m=>m.id);
assert.deepEqual(names(),[]);
b.makeChoices('move 1','move 1');
assert.deepEqual(names(),['icepunch']);
b.makeChoices('move 1','move 2');
assert.deepEqual(names(),['icepunch']);
b.makeChoices('move 1','switch 2');
assert.deepEqual(names(),[]);
b.makeChoices('move 1','switch 2');
assert.deepEqual(names(),['icepunch']);
assert.deepEqual(names(),['icepunch']);
assert.equal(p.choose(b.p1),p.choose(b.p1,{remember:false}));
assert.match(p.choose(b.p1,{remember:true}),/^move /);
b.destroy();
"""
    subprocess.run(
        ["node", "-e", script, str(SHOWDOWN_ROOT)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )

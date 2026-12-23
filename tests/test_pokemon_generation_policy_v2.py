"""Decision regressions for the versioned Gen III greedy policy."""

import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned simulator")
def test_corrected_decisions_without_private_stats_or_simulator_events():
    script = r"""
const assert=require('node:assert/strict'),{Battle}=require(process.argv[1]);
const p=require(process.argv[2]);
function battle(species,moves,foe,ability,item=''){
return new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
p1:{team:[{species,moves,level:100,happiness:255,item}]},
p2:{team:[{species:foe,ability,level:100,moves:['Tackle']}]}});
}
for(const [species,moves,foe,ability,expected] of [
['Snorlax',['Return','Tackle'],'Blissey','Natural Cure','move 1'],
['Salamence',['Earthquake','Crunch'],'Gengar','Levitate','move 2'],
['Blastoise',['Surf','Bite'],'Shedinja','Wonder Guard','move 2']]){
 const b=battle(species,moves,foe,ability);
 const before=JSON.stringify(b.prng.getSeed());
 b.runEvent=()=>{throw Error('Estimation dispatched an event')};
 assert.equal(p.choose(b.p1),expected);
 const values=moves.map(m=>p.score(b.p1,b.dex.moves.get(m)));
 b.p2.active[0].storedStats.def=999;b.p2.active[0].storedStats.spd=999;
 b.p2.active[0].ability='waterabsorb';b.p2.active[0].item='leftovers';
 assert.deepEqual(moves.map(m=>p.score(b.p1,b.dex.moves.get(m))),values);
 assert.equal(JSON.stringify(b.prng.getSeed()),before);
 b.destroy();
}
const b=battle('Salamence',['Earthquake','Crunch'],'Blissey','Natural Cure');
const me=b.p1.active[0],move=b.dex.moves.get('earthquake');
const original=p.score(b.p1,move),attack=p.ownAttack(me,true);
me.item='choiceband';
assert.equal(p.ownAttack(me,true),Math.floor(attack*1.5));
assert(p.score(b.p1,move)>original*1.4);
me.happiness=0;
assert.equal(p.resolved(b.p1,b.dex.moves.get('frustration')).basePower,102);
b.p2.active[0].species=b.dex.species.get('Ninetales');
b.p2.active[0].status='frz';
assert.equal(p.immune(b.p1,b.dex.moves.get('flamethrower')),false);
b.p2.active[0].species=b.dex.species.get('Jolteon');
assert.equal(p.immune(b.p1,b.dex.moves.get('thunderwave')),false);
b.p2.active[0].species=b.dex.species.get('Flygon');
assert.equal(p.score(b.p1,b.dex.moves.get('thunderwave')),0);
me.hp=1;
b.p2.active[0].species=b.dex.species.get('Gengar');
assert.equal(p.score(b.p1,b.dex.moves.get('recover')),35);
assert.equal(p.knownAbility(b.p2.active[0]),'levitate');
b.destroy();
"""
    subprocess.run(
        [
            "node",
            "-e",
            script,
            str(SHOWDOWN_ROOT),
            str(Path("pokemon/generation_policy_v2.js").resolve()),
        ],
        check=True,
    )

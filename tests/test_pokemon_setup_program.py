import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Showdown required")
def test_setup_and_waste_guards():
    script = r"""
const assert=require('node:assert/strict');
const {Battle}=require(process.argv[1]);
const p=require('./pokemon/program_player');
function check(species,moves,action,modify=()=>{},wanted='move 1') {
 const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
 p1:{name:'a',team:[{species,moves,level:50}]},
 p2:{name:'b',team:[{species:'Snorlax',moves:['Body Slam'],level:50}]}});
 modify(b.p1,b.p2);
 const choice=p.choose(b.p1,[['always',action],['always','damage']]);
 assert.equal(choice,wanted,action);assert(b.p1.choose(choice)); b.destroy();
}
check('Alakazam',['Reflect','Psychic'],'reflect');
check('Alakazam',['Reflect','Psychic'],'reflect',s=>s.sideConditions.reflect={},'move 2');
check('Alakazam',['Light Screen','Psychic'],'lightscreen');
check('Alakazam',['Calm Mind','Psychic'],'setup');
check('Scizor',['Swords Dance','Slash'],'setup');
check('Scizor',['Swords Dance','Slash'],'setup',s=>s.active[0].boosts.atk=6,'move 2');
check('Alakazam',['Toxic','Psychic'],'toxic');
check('Alakazam',['Toxic','Psychic'],'toxic',(s,f)=>f.active[0].status='psn','move 2');
check('Alakazam',['Substitute','Psychic'],'substitute');
check('Alakazam',['Substitute','Psychic'],'substitute',s=>s.active[0].hp=1,'move 2');
check('Alakazam',['Recover','Psychic'],'recovery',s=>s.active[0].hp=1);
check('Alakazam',['Recover','Psychic'],'recovery',()=>{},'move 2');
check('Alakazam',['Protect','Psychic'],'protect',(s,f)=>f.active[0].status='tox');
check('Alakazam',['Protect','Psychic'],'protect',()=>{},'move 2');
check('Sceptile',['Leech Seed','Leaf Blade'],'leechseed');
check('Sceptile',['Leech Seed','Leaf Blade'],'leechseed',(s,f)=>f.active[0].volatiles.leechseed={},'move 2');
check('Swampert',['Mud-Slap','Surf'],'accuracy');
check('Swampert',['Mud-Slap','Surf'],'accuracy',(s,f)=>f.active[0].boosts.accuracy=-6,'move 2');
check('Metagross',['Agility','Psychic'],'agility',s=>s.active[0].boosts.spe=-6);
check('Metagross',['Agility','Psychic'],'agility',()=>{},'move 2');
check('Alakazam',['Reflect','Psychic'],'reflect',s=>s.activeRequest.active[0].moves[0].disabled=true,'move 2');
"""
    subprocess.run(
        ["node", "-e", script, str(SHOWDOWN_ROOT)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )

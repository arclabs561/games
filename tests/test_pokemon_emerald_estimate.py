import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned Showdown")
def test_screens_and_fixed_damage_change_real_decision():
    code = r"""
const assert=require('node:assert/strict');
const {Battle}=require(process.argv[1]);
const player=require('./pokemon/emerald_player');
const set=(species,moves,ability)=>({species,moves,ability,level:50,nature:'Hardy',
ivs:{hp:16,atk:16,def:16,spa:16,spd:16,spe:16},evs:{hp:0,atk:0,def:0,spa:0,spd:0,spe:0}});
const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
p1:{name:'p1',team:[set('Blissey',['Seismic Toss','Tackle'],'Natural Cure')]},
p2:{name:'p2',team:[set('Snorlax',['Body Slam','Thunderbolt'],'Immunity')]}});
try {
 const a=b.p1.active[0],z=b.p2.active[0];
 const calc=(id,modern=true)=>player.damage(b,z,a,b.dex.moves.get(id),false,'',{dynamicMoves:modern});
 const physical=calc('bodyslam'),special=calc('thunderbolt');
 b.p1.addSideCondition('reflect',a);
 assert.equal(calc('bodyslam'),physical/2);
 assert.equal(calc('bodyslam',false),physical);
 assert.equal(calc('thunderbolt'),special);
 b.p1.addSideCondition('lightscreen',a);
 assert.equal(calc('thunderbolt'),special/2);
 const toss=b.dex.moves.get('seismictoss');
 assert.equal(player.damage(b,a,z,toss,true,'',{dynamicMoves:true}),50);
 assert.equal(b.actions.getDamage(a,z,toss),50);
 assert.equal(player.choose(b.p1),'move 2');
 assert.equal(player.choose(b.p1,{dynamicMoves:true}),'move 1');
 // Screens do not reduce fixed damage, and type immunity still prevents it.
 b.p2.addSideCondition('reflect',z);
 assert.equal(player.damage(b,a,z,toss,true,'',{dynamicMoves:true}),50);
}finally{b.destroy()}
const ghost=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
p1:{team:[set('Blissey',['Seismic Toss'],'Natural Cure')]},
p2:{team:[set('Gengar',['Night Shade'],'Levitate')]}});
try{assert.equal(player.damage(ghost,ghost.p1.active[0],ghost.p2.active[0],ghost.dex.moves.get('seismictoss'),true,'',{dynamicMoves:true}),0)}finally{ghost.destroy()}
"""
    subprocess.run(
        ["node", "-e", code, str(SHOWDOWN_ROOT)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )

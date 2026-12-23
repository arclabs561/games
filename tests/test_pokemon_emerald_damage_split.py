import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned Showdown")
def test_emerald_categories_and_dynamic_own_moves():
    script = r"""
const assert=require('node:assert/strict');
const {Battle}=require(process.argv[1]);
const p=require('./pokemon/emerald_player');
const mon={species:'Castform',ability:'Forecast',level:50,nature:'Hardy',
moves:['Hidden Power','Weather Ball','Bite','Shadow Ball'],
ivs:{hp:31,atk:31,def:31,spa:31,spd:31,spe:31}};
const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
p1:{name:'a',team:[mon]},p2:{name:'b',team:[{species:'Blissey',ability:'Natural Cure',level:50,moves:['Soft-Boiled']}] }});
try {
 const me=b.p1.active[0],foe=b.p2.active[0],dex=b.dex;
 for(const [id,cat] of [['bite','Special'],['mudslap','Physical'],['shadowball','Physical']])
   assert.equal(dex.moves.get(id).category,cat);
 const calc=(m,options={},weather='')=>p.damage(b,me,foe,m,true,weather,options);
 const hidden=dex.moves.get('hiddenpower');
 assert.equal(me.hpType,'Dark');assert.equal(me.hpPower,70);
 const expected={...hidden,type:'Dark',category:'Special',basePower:70};
 assert.equal(calc(hidden,{dynamicMoves:true}),calc(expected));
 assert.notEqual(calc(hidden),calc(expected));
 const ball=dex.moves.get('weatherball');
 const wet={...ball,type:'Water',category:'Special',basePower:100};
 assert.equal(calc(ball,{dynamicMoves:true},'raindance'),calc(wet,{},'raindance'));
 assert.equal(calc(ball,{dynamicMoves:true}),calc(ball));
 // Resolving the real move agrees with the category/type the estimator uses.
 let observed;
 b.onEvent('ModifyMove',b.format,move=>{if(move.id==='weatherball')observed={type:move.type,category:move.category,power:move.basePower}});
 b.field.setWeather('raindance',me);
 b.makeChoices('move 2','move 1');
 assert.deepEqual(observed,{type:'Water',category:'Special',power:100});
} finally {b.destroy()}
"""
    subprocess.run(
        ["node", "-e", script, str(SHOWDOWN_ROOT)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=30,
    )

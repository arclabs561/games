import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned simulator")
def test_zero_policy_replicates_v2_and_counters_balance():
    code = r"""
const assert=require('node:assert/strict'),w=require(process.argv[1]);
const p=require('./pokemon/p46'),v=require('./pokemon/generation_policy_v2');
const obs=require('./pokemon/universal_obs');
const team=[{species:'Salamence',moves:['Return','Crunch','Earthquake'],ability:'Intimidate'},
{species:'Blastoise',moves:['Surf','Ice Beam'],ability:'Torrent'},
{species:'Snorlax',moves:['Return','Rest'],ability:'Thick Fat'}].map(m=>({...m,level:100,happiness:255}));
const rival=[{species:'Gengar',moves:['Thunderbolt','Psychic'],ability:'Levitate'},
{species:'Shedinja',moves:['Shadow Ball'],ability:'Wonder Guard'},
{species:'Blissey',moves:['Seismic Toss','Soft-Boiled'],ability:'Natural Cure'}].map(m=>({...m,level:100}));
for(const reverse of [false,true]){
 const game={gen:3,team,rival,reverse,seed:[1,2,3,4]};
 const actual=w.run({games:[game],policy:Array(10).fill(0),opponent:'V'})[0];
 const chooser=s=>v.choose(obs.publicWeather(s));
 const r=p.play({...game,team:reverse?rival:team,rival:reverse?team:rival,reportWinner:true},[chooser,chooser]);
 const outcome=r.cap?'C':!r.winner?'D':r.winner===(reverse?'p2':'p1')?'W':'L';
 assert.equal(actual.outcome,outcome);
 assert.equal(actual.stats.changes_v2||0,0);
 assert.equal(actual.stats.decisions,Object.entries(actual.stats).filter(([k])=>k.startsWith('chosen_')).reduce((s,[,n])=>s+n,0));
 assert(Object.values(actual.stats).every(Number.isInteger));
}
for(const opponent of ['V','G']){
 const r=w.run({games:[{gen:3,team,rival,seed:[4,3,2,1]}],policy:Array(10).fill(4),opponent})[0];
 assert(['W','L','C','D'].includes(r.outcome));
 assert(r.stats.decisions>0);
}
"""
    subprocess.run(
        ["node", "-e", code, str(Path("pokemon/p61_worker.js").resolve()), str(SHOWDOWN_ROOT)],
        check=True,
    )

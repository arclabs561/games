"""Source-backed singles switch branches, using actual Showdown objects."""

import json
import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT

SIM = SHOWDOWN_ROOT
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown required")
def test_cartridge_switch_branches():
    script = r"""
const {Battle}=require(process.argv[1]);
const {chooseSwitch}=require('./pokemon/p20_switch');
const mon=(species,moves)=>({species,level:100,moves});
function run(team,foe,edit,rng=()=>.8){
 const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],p1:{name:'a',team},p2:{name:'b',team:[foe]}});
 edit(b.p1,b.p2);const action=chooseSwitch(b.p1,rng);b.destroy();return action;
}
const forced=run([mon('Snorlax',['Tackle']),mon('Venusaur',['Razor Leaf']),mon('Charizard',['Solar Beam'])],mon('Blastoise',['Surf']),s=>{s.activeRequest={forceSwitch:[true]};s.active[0].hp=0});
const trapped=run([mon('Gengar',['Night Shade']),mon('Blastoise',['Surf'])],mon('Dugtrio',['Earthquake']),(s,f)=>{f.active[0].ability='arenatrap';s.active[0].volatiles.perishsong={duration:1}});
const perish=run([mon('Snorlax',['Tackle']),mon('Blastoise',['Surf'])],mon('Golem',['Earthquake']),s=>{s.active[0].volatiles.perishsong={duration:1}});
const absorb=run([mon('Snorlax',['Tackle']),mon('Vaporeon',['Surf'])],mon('Blastoise',['Surf']),(s,f)=>{s.pokemon[1].ability='waterabsorb';s.active[0].attackedBy=[{move:'surf',source:f.active[0]}]},()=>1/65536);
const raised=run([mon('Snorlax',['Tackle']),mon('Gengar',['Thunderbolt'])],mon('Blastoise',['Surf']),s=>{s.active[0].boosts.atk=4});
console.log(JSON.stringify({forced,trapped,perish,absorb,raised}));
"""
    result = json.loads(subprocess.check_output(["node", "-e", script, str(SIM)], cwd=ROOT))
    # Source selects the candidate weak to Water ahead of its resistant rival.
    assert result == dict(
        forced="switch 3", trapped=None, perish="switch 2", absorb="switch 2", raised=None
    )

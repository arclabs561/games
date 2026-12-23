"""Corrected player edge cases with the Gen III move and species tables."""

import json
import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT

ROOT = Path(__file__).resolve().parents[1]
SIM = SHOWDOWN_ROOT


@pytest.mark.skipif(not SIM.exists(), reason="Requires pinned Showdown")
def test_player_edge_cases():
    script = r"""
const {Dex}=require(process.argv[1]);
const p=require('./pokemon/emerald_player');
const dex=Dex.mod('gen3');
const shed={species:dex.species.get('Shedinja'),level:50,boosts:{},maxhp:1,status:''};
const ghost={species:dex.species.get('Gengar'),level:50,boosts:{},status:''};
const own={species:dex.species.get('Snorlax'),level:50,boosts:{},ability:'immunity',status:'par',
getStat:()=>107};
const battle={dex,field:{weather:''}};
const hit=p.damage(battle,own,shed,dex.moves.get('Struggle'));
const ghostHit=p.damage(battle,own,ghost,dex.moves.get('Struggle'));
console.log(JSON.stringify({
hp:p.estimate(shed,'hp'),sand:p.residual(shed,'sandstorm'),hail:p.residual(shed,'hail'),
speed:p.speedOf(own,true,''),hit,ghostHit,wait:p.choose({activeRequest:{wait:true}})}));
"""
    result = json.loads(
        subprocess.check_output(["node", "-e", script, str(SIM)], cwd=ROOT, text=True)
    )
    assert result["hp"] == result["sand"] == result["hail"] == 1
    assert result["speed"] == 26
    assert result["hit"] > 0 and result["ghostHit"] > 0
    assert result["wait"] is None


@pytest.mark.skipif(not SIM.exists(), reason="Requires pinned Showdown")
def test_player_choices_and_revealed_counter():
    script = r"""
const {Battle,Dex}=require(process.argv[1]);
const p=require('./pokemon/emerald_player');
const dex=Dex.mod('gen3');
const team = species=>[{species,level:50,moves:['Strength','Rest','Toxic','Protect']}];
const battle=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
p1:{name:'A',team:team('Snorlax')},p2:{name:'B',team:team('Wobbuffet')}});
const choice=p.choose(battle.p1);
const ok=battle.p1.choose(choice);
const me=battle.p1.active[0], foe=battle.p2.active[0];
foe.lastMove=dex.moves.get('Strength');
const counter=p.damage(battle,me,foe,dex.moves.get('Counter'));
foe.lastMove=dex.moves.get('Surf');
const wrong=p.damage(battle,me,foe,dex.moves.get('Counter'));
battle.destroy();
console.log(JSON.stringify({choice,ok,counter,wrong}));
"""
    result = json.loads(
        subprocess.check_output(["node", "-e", script, str(SIM)], cwd=ROOT, text=True)
    )
    assert result["ok"]
    assert result["choice"].startswith("move ")
    assert result["counter"] > 0
    assert result["wrong"] == 0

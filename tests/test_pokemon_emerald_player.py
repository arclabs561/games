"""Corrected player edge cases with the Gen III move and species tables."""

import json
import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT

ROOT = Path(__file__).resolve().parents[1]
SIM = SHOWDOWN_ROOT


@pytest.mark.skipif(not SIM.exists(), reason="Requires pinned Showdown")
def test_absorb_player_uses_observed_absorption_without_reading_hidden_ability():
    script = r"""
const {Battle}=require(process.argv[1]);
const assert=require('node:assert/strict');
const player=require('./pokemon/tactical_retaliation');
const historical=require('./pokemon/p100_player').create();
const seen=require('./pokemon/absorb_player').create();
const mon=(species,ability)=>({species,ability,level:50,moves:['Splash']});
for (const ability of ['Damp','Water Absorb']) {
  const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
    p1:{team:[{species:'Tentacool',level:50,moves:['Waterfall','Poison Sting']}]},
    p2:{team:[mon('Poliwhirl',ability),mon('Poliwag','Damp')]}});
  try {
    assert.equal(seen(b.p1),'move 1');
    b.makeChoices('move 1','move 1');
    assert.equal(historical(b.p1),'move 1');
    assert.equal(player.choose(b.p1),'move 1');
    assert.equal(seen(b.p1),ability==='Damp'?'move 1':'move 2');
    b.makeChoices('move 1','switch 2');
    assert.equal(seen(b.p1),'move 1');
  } finally {b.destroy()}
}
"""
    subprocess.run(["node", "-e", script, str(SIM)], cwd=ROOT, check=True, timeout=45)


@pytest.mark.skipif(not SIM.exists(), reason="Requires pinned Showdown")
def test_tower_player_can_bring_in_slot_three_before_slot_two():
    script = r"""
const {Battle}=require(process.argv[1]);
const assert=require('node:assert/strict');
const player=require('./pokemon/p100_player').create();
const mon=(species,move)=>({species,level:50,moves:[move]});
for(const forced of [false,true]){
  for(const reverse of [false,true]){
    const reserves=[mon('Wingull','Surf'),mon('Swampert','Earthquake')];
    if(reverse)reserves.reverse();
    const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
      p1:{team:[mon('Magikarp','Tackle'),...reserves]},
      p2:{team:[mon('Raichu','Thunderbolt')]}});
    try {
      if(forced){
        b.makeChoices('move 1','move 1');
        assert.ok(b.p1.activeRequest.forceSwitch[0]);
      }
      const choice=player(b.p1);
      assert.equal(choice,reverse?'switch 2':'switch 3');
      if(forced)assert.ok(b.choose('p1',choice));
      else b.makeChoices(choice,'move 1');
      assert.equal(b.p1.active[0].species.name,'Swampert');
    } finally {b.destroy()}
  }
}
"""
    subprocess.run(["node", "-e", script, str(SIM)], cwd=ROOT, check=True, timeout=45)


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


@pytest.mark.skipif(not SIM.exists(), reason="Requires pinned Showdown")
def test_friendship_and_hidden_power_use_known_build_and_preserve_legacy():
    script = r"""
const {Battle}=require(process.argv[1]);
const assert=require('node:assert/strict'),p=require('./pokemon/emerald_player');
const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
 p1:{team:[{species:'Snorlax',moves:['Return','Frustration','Strength','Hidden Power'],level:50}]},
 p2:{team:[{species:'Blissey',moves:['Tackle'],level:50}]}});
const me=b.p1.active[0],foe=b.p2.active[0],options={buildAware:true,dynamicMoves:true};
const score=(m,own=true)=>p.damage(b,own?me:foe,own?foe:me,m,own,'',options);
const friendship=['Return','Frustration'].map(name=>b.dex.moves.get(name));
for(let h=0;h<=255;h++){
 me.happiness=h;
 for(const m of friendship)assert.equal(score(m),score({...m,id:'strength',basePower:m.basePowerCallback(me)}));
}
me.happiness=255;
assert.equal(p.choose(b.p1),'move 3');
assert.equal(p.choose(b.p1,options),'move 1');
me.happiness=0;
assert.equal(p.choose(b.p1,options),'move 2');
const hidden=b.dex.moves.get('hiddenpower');
assert.equal(score(hidden),score({...hidden,id:'mock',type:me.hpType,category:'Special',basePower:me.hpPower}));
const original=score(friendship[0],false);
foe.happiness=0;
assert.equal(score(friendship[0],false),original);
assert.equal(friendship[0].basePower,0);
b.destroy();
"""
    subprocess.run(["node", "-e", script, str(SIM)], cwd=ROOT, check=True, timeout=15)


@pytest.mark.skipif(not SIM.exists(), reason="Requires pinned Showdown")
def test_counter_and_mirror_coat_keep_fixed_damage_in_nested_estimates():
    script = r"""
const {Battle}=require(process.argv[1]);
const assert=require('node:assert/strict'),player=require('./pokemon/tactical_retaliation');
for(const [hit,reply,amount] of [['Seismic Toss','Counter',50],['Dragon Rage','Mirror Coat',40]]){
 const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
   p1:{team:[{species:'Wobbuffet',moves:[reply,'Tackle'],level:50}]},
   p2:{team:[{species:'Snorlax',moves:[hit],level:50}]}});
 try {
   const me=b.p1.active[0],foe=b.p2.active[0],options={dynamicMoves:true,buildAware:true};
   const hp=foe.hp;
   b.makeChoices('move 1','move 1');
   assert.equal(foe.lastMove.id,b.dex.moves.get(hit).id);
   assert.equal(hp-foe.hp,2*amount);
   assert.equal(player.damage(b,me,foe,b.dex.moves.get(reply),true,'',options),hp-foe.hp);
   assert.equal(player.choose(b.p1),'move 1');
   me.hp=amount;
   assert.equal(player.damage(b,me,foe,b.dex.moves.get(reply)),0);
   assert.equal(player.choose(b.p1),'move 2');
 } finally {b.destroy()}
}
"""
    subprocess.run(["node", "-e", script, str(SIM)], cwd=ROOT, check=True, timeout=15)

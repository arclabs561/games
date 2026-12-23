"use strict";
// Greedy estimates with a neutral opponent-stat prior. No opponent private sets.
function prior(p,stat) {
 const base=p.species.baseStats[stat], level=p.level;
 return stat==="hp"?Math.floor((2*base+15)*level/100)+level+10:
 Math.floor((2*base+15)*level/100)+5;
}
function resolved(side,raw) {
 const move={...raw}, me=side.active[0], b=side.battle;
 if(move.id.startsWith("hiddenpower")) {
  move.type=me.hpType;move.basePower=b.gen<=5?me.hpPower:60;
 }
 if(move.id==="weatherball"){
  const types={sunnyday:"Fire",raindance:"Water",sandstorm:"Rock",hail:"Ice",snow:"Ice"};
  const weather=b.field.effectiveWeather();
  if(types[weather]){move.type=types[weather];move.basePower*=2;}
 }
 if(b.gen<=3 && move.category!=="Status")
  move.category=["Fire","Water","Grass","Electric","Ice","Psychic","Dragon","Dark"].includes(move.type)?"Special":"Physical";
 return move;
}
function score(side,raw) {
 const b=side.battle, me=side.active[0], foe=side.foe.active[0],m=resolved(side,raw);
 if(m.category==="Status") {
  if(m.heal && me.hp<me.maxhp/2)return 35;
  if(m.id==="rest" && me.hp<me.maxhp/3 && !me.status)return 30;
  if(m.status&&!foe.status&&b.dex.getImmunity(m.status,foe.species))return 8;
  if(m.boosts&&m.target==="self"&&Object.entries(m.boosts).some(([s,n])=>n>0&&me.boosts[s]<2))return 4;
  if(m.sideCondition&&!side.sideConditions[m.sideCondition])return 3;
  return 0;
 }
 if(!b.dex.getImmunity(m.type,foe.species))return 0;
 if(m.damage==="level")return me.level;
 if(typeof m.damage==="number")return m.damage;
 const physical=m.category==="Physical", attack=me.getStat(physical?"atk":"spa",false,true);
 const defense=prior(foe,physical?"def":"spd");
 const boost=foe.boosts[physical?"def":"spd"]||0;
 const factor=boost>=0?(2+boost)/2:2/(2-boost);
 let amount=((2*me.level/5+2)*m.basePower*attack/defense/factor/50+2);
 if(me.getTypes().includes(m.type))amount*=1.5;
 amount*=2**b.dex.getEffectiveness(m.type,foe.species);
 if(physical&&me.status==="brn"&&me.ability!=="guts")amount*=.5;
 const weather=b.field.effectiveWeather();
 if(weather==="sunnyday")amount*=m.type==="Fire"?1.5:m.type==="Water"?.5:1;
 if(weather==="raindance")amount*=m.type==="Water"?1.5:m.type==="Fire"?.5:1;
 return amount*(m.accuracy===true?1:m.accuracy/100);
}
function choose(side) {
 const req=side.activeRequest;
 if(!req||req.wait)return null;
 if(req.teamPreview)return "team "+side.pokemon.map((_,i)=>i+1).join("");
 if(req.forceSwitch)return "switch "+(side.pokemon.findIndex(p=>!p.fainted&&!p.isActive)+1);
 const moves=req.active[0].moves;
 if(moves.length===1&&["recharge","struggle"].includes(moves[0].id))return "move 1";
 const legal=moves.map((m,i)=>({m,i})).filter(x=>!x.m.disabled&&x.m.pp>0);
 if(!legal.length)return "move 1";
 legal.sort((a,z)=>score(side,side.battle.dex.moves.get(z.m.id))-score(side,side.battle.dex.moves.get(a.m.id))||a.i-z.i);
 return "move "+(legal[0].i+1);
}
module.exports={choose,score,resolved,prior};

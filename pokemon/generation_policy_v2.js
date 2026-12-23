"use strict";
// Versioned Gen III greedy estimates. Approximate damage with a public-stat prior.
// Never dispatch simulator events while estimating. Opponent abilities are inferred
// only when the species has one ability. Revealed or changed abilities are omitted.
// No voluntary switching, detailed status planning or counter-damage prediction.
function prior(p,stat) {
 const base=p.species.baseStats[stat], level=p.level;
 return stat==="hp"?Math.floor((2*base+15)*level/100)+level+10:
 Math.floor((2*base+15)*level/100)+5;
}
const id=x=>String(x).toLowerCase().replace(/[^a-z0-9]/g,"");
function knownAbility(p) {
 const options=[...new Set(Object.values(p.species.abilities).map(id))];
 return options.length===1?options[0]:"";
}
function immune(side,m) {
 const foe=side.foe.active[0], dex=side.battle.dex;
 if(m.id==="struggle")return false;
 if(!dex.getImmunity(m.type,foe.species))return true;
 const a=knownAbility(foe);
 if(a==="levitate"&&m.type==="Ground")return true;
 if(a==="voltabsorb"&&m.type==="Electric"&&m.id!=="thunderwave")return true;
 if(a==="waterabsorb"&&m.type==="Water")return true;
 if(a==="flashfire"&&m.type==="Fire"&&foe.status!=="frz")return true;
 return a==="wonderguard"&&m.category!=="Status"&&dex.getEffectiveness(m.type,foe.species)<=0;
}
function ownAttack(me,physical) {
 let value=me.getStat(physical?"atk":"spa",false,true);
 if(physical){
  if(me.item==="choiceband")value*=1.5;
  if(["hugepower","purepower"].includes(me.ability))value*=2;
  if(me.ability==="guts"&&me.status)value*=1.5;
  if(me.item==="thickclub"&&["Cubone","Marowak"].includes(me.species.name))value*=2;
 }else{
  if(me.item==="lightball"&&me.species.name==="Pikachu")value*=2;
  if(me.item==="deepseatooth"&&me.species.name==="Clamperl")value*=2;
  if(me.item==="souldew"&&["Latios","Latias"].includes(me.species.name))value*=1.5;
 }
 return Math.floor(value);
}
function resolved(side,raw) {
 const move={...raw}, me=side.active[0], b=side.battle;
 if(move.id.startsWith("hiddenpower")) {
  move.type=me.hpType;move.basePower=b.gen<=5?me.hpPower:60;
 }
 if(move.id==="return")move.basePower=Math.floor(me.happiness*10/25)||1;
 if(move.id==="frustration")move.basePower=Math.floor((255-me.happiness)*10/25)||1;
 if(["waterspout","eruption"].includes(move.id))move.basePower=Math.max(1,Math.floor(150*me.hp/me.maxhp));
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
 if(m.category!=="Status" && immune(side,m))return 0;
 if(m.id==="thunderwave" && immune(side,m))return 0;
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
 const physical=m.category==="Physical", attack=ownAttack(me,physical);
 const defense=prior(foe,physical?"def":"spd");
 const boost=foe.boosts[physical?"def":"spd"]||0;
 const factor=boost>=0?(2+boost)/2:2/(2-boost);
 let amount=((2*me.level/5+2)*m.basePower*attack/defense/factor/50+2);
 if(me.types.includes(m.type))amount*=1.5;
 amount*=2**b.dex.getEffectiveness(m.type,foe.species);
 if(physical&&me.status==="brn"&&me.ability!=="guts")amount*=.5;
 const weather=b.field.effectiveWeather();
 if(weather==="sunnyday")amount*=m.type==="Fire"?1.5:m.type==="Water"?.5:1;
 if(weather==="raindance")amount*=m.type==="Water"?1.5:m.type==="Fire"?.5:1;
 return amount*(m.accuracy===true?1:m.accuracy/100);
}
function choose(side) {
 if(side.battle.gen!==3)throw Error("Generation III policy required");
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
module.exports={choose,score,resolved,prior,immune,ownAttack,knownAbility};

// Observable, bounded action features. No opponent private sets or future RNG.
"use strict";
const legacyNames = [
"bias","switch","forced","turn","own_hp","foe_hp","own_status","foe_status",
"own_remaining","own_team_hp","revealed_moves","previous_switch","rain","sun","sand","hail",
"own_spikes","foe_spikes","physical","special","status_move","power","accuracy","priority",
"stab","effectiveness","damage_fraction","ko_chance_proxy","faster","incoming_fraction",
"heal","setup","inflict_status","protect","pp","switch_hp","switch_risk","switch_damage",
"attack_stage","special_stage","speed_stage","resistance","revealed_damage_fraction",
];
const bound=x=>Math.max(-1,Math.min(1,Number.isFinite(x)?x:0));
const stage=x=>x>=0?(2+x)/2:2/(2-x);
function legacyEncode(side,previousSwitchTurn=-10){
 const req=side.activeRequest;
 if(!req||req.wait)return [];
 const b=side.battle,dex=b.dex,me=side.active[0],actual=side.foe.active[0];
 if(!me||!actual)return [];
 const hp=actual.hp?Math.max(1,Math.floor(48*actual.hp/actual.maxhp))/48:0;
 const foe={species:actual.species,level:actual.level,status:actual.status,
   boosts:{...actual.boosts},hp};
 const stats=(p,k,own)=>own?p.getStat(k):k==="hp"?
   (p.species.name==="Shedinja"?1:Math.floor((2*p.species.baseStats.hp+37)*p.level/100)+p.level+10):
   (Math.floor((2*p.species.baseStats[k]+37)*p.level/100)+5)*stage(p.boosts[k]||0);
 const weather=b.field.weather;
 const effective=(m,p)=>m.id==="struggle"?1:dex.getImmunity(m.type,p.species)?2**dex.getEffectiveness(m.type,p.species):0;
 const dmg=(p,q,m,own)=>{
   if(m.category==="Status")return 0;
   const phys=m.category==="Physical";
   let value=(((2*p.level/5+2)*m.basePower*stats(p,phys?"atk":"spa",own)/stats(q,phys?"def":"spd",!own)/50)+2)*.925;
   value*=effective(m,q)*(p.species.types.includes(m.type)?1.5:1);
   if(phys&&p.status==="brn")value*=.5;
   if(weather==="raindance")value*=m.type==="Water"?1.5:m.type==="Fire"?.5:1;
   if(weather==="sunnyday")value*=m.type==="Fire"?1.5:m.type==="Water"?.5:1;
   return value*(m.accuracy===true?1:Number(m.accuracy)/100);
 };
 const revealed=new Set();
 for(const line of b.log){
   const parts=line.split("|");
   if(parts[1]==="move"&&parts[2]===String(actual))revealed.add(parts[3]);
 }
 const known=[...revealed].map(m=>dex.moves.get(m)).filter(m=>m.category!=="Status");
 const threats=known.length?known:foe.species.types.map(type=>({type,category:["Fire","Water","Grass","Electric","Ice","Psychic","Dragon","Dark"].includes(type)?"Special":"Physical",basePower:80,accuracy:100}));
 const risk=p=>Math.max(0,...threats.map(m=>dmg(foe,p,m,false)));
 const foeMax=stats(foe,"hp",false),incoming=risk(me);
 const living=side.pokemon.filter(p=>!p.fainted);
 const shared={
 bias:1,forced:Number(req.forceSwitch?.some(Boolean)),turn:b.turn/100,
 own_hp:me.hp/me.maxhp,foe_hp:hp,own_status:Number(Boolean(me.status)),foe_status:Number(Boolean(foe.status)),
 own_remaining:living.length/3,own_team_hp:living.reduce((s,p)=>s+p.hp/p.maxhp,0)/3,
 revealed_moves:revealed.size/4,previous_switch:Number(previousSwitchTurn===b.turn-1),
 rain:Number(weather==="raindance"),sun:Number(weather==="sunnyday"),sand:Number(weather==="sandstorm"),hail:Number(weather==="hail"),
 own_spikes:(side.sideConditions.spikes?.layers||0)/3,foe_spikes:(side.foe.sideConditions.spikes?.layers||0)/3,
 faster:Number(stats(me,"spe",true)>stats(foe,"spe",false)),incoming_fraction:incoming/me.maxhp,
 attack_stage:(me.boosts.atk||0)/6,special_stage:(me.boosts.spa||0)/6,speed_stage:(me.boosts.spe||0)/6,
 revealed_damage_fraction:known.length?incoming/me.maxhp:0,
 };
 const result=[];
 function push(action,fields){const values={...shared,...fields};result.push({action,x:legacyNames.map(n=>bound(values[n]||0))})}
 if(!shared.forced){
   const active=req.active?.[0];
   if(!active)return [];
   active.moves.forEach((v,i)=>{
    if(v.disabled||v.pp===0)return;
    const m=dex.moves.get(v.id),hit=dmg(me,foe,m,true);
    const boosts=m.boosts&&m.target==="self"?Object.values(m.boosts).filter(n=>n>0).reduce((a,b)=>a+b,0):0;
    push("move "+(i+1),{physical:Number(m.category==="Physical"),special:Number(m.category==="Special"),status_move:Number(m.category==="Status"),
      power:m.basePower/150,accuracy:m.accuracy===true?1:Number(m.accuracy)/100,priority:m.priority/5,
      stab:Number(me.species.types.includes(m.type)),effectiveness:effective(m,foe)/4,
      damage_fraction:hit/foeMax,ko_chance_proxy:Number(hit>=hp*foeMax),heal:m.heal?m.heal[0]/m.heal[1]:Number(m.id==="rest"),
      setup:boosts/3,inflict_status:Number(Boolean(m.status)),protect:Number(m.id==="protect"||m.id==="detect"),pp:v.pp/40});
   });
 }
 if(shared.forced||(!req.active[0].trapped&&!req.active[0].maybeTrapped&&!me.trapped)){
  side.pokemon.forEach((p,i)=>{
   if(p.fainted||p.isActive)return;
   const next=risk(p),best=Math.max(0,...p.moveSlots.filter(s=>s.pp>0&&!s.disabled).map(s=>dmg(p,foe,dex.moves.get(s.id),true)));
   push("switch "+(i+1),{switch:1,switch_hp:p.hp/p.maxhp,switch_risk:next/p.maxhp,switch_damage:best/foeMax,
       resistance:(incoming/me.maxhp-next/p.maxhp)});
  });
 }
 return result;
}

// Schema two retains the original prefix and adds action identity and effects.
const weatherNames=["raindance","sunnyday","sandstorm","hail"];
const statNames=["atk","def","spa","spd","spe","accuracy","evasion"];
const statuses=["brn","par","slp","psn","tox","frz"];
const types=["Normal","Fire","Water","Electric","Grass","Ice","Fighting","Poison","Ground","Flying","Psychic","Bug","Rock","Ghost","Dragon","Dark","Steel"];
const extraNames=[
 ...weatherNames.map(x=>"sets_"+x), "targets_self","targets_foe","targets_field",
 ...statNames.map(x=>"own_change_"+x),...statNames.map(x=>"foe_change_"+x),
 ...statuses.map(x=>"causes_"+x),...statuses.map(x=>"own_"+x),...statuses.map(x=>"foe_"+x),
 ...types.map(x=>"move_type_"+x.toLowerCase()),
 "sets_spikes","sets_reflect","sets_lightscreen","substitute","rest","sleep_talk","taunt","encore","disable","leech_seed","perish_song","phaze","baton_pass","trap","destiny_bond","heal_bell","safeguard","haze","known_immunity","effective_speed_edge",
 ...statNames.map(x=>"foe_stage_"+x),
];
const names=[...legacyNames,...extraNames];
const norm=x=>String(x||"").toLowerCase().replace(/[^a-z0-9]/g,"");
function encode(side,last=-10,legacy=false){
 const rows=legacyEncode(side,last);
 if(legacy||!rows.length)return rows;
 const me=side.active[0],foe=side.foe.active[0],battle=side.battle,dex=battle.dex;
 const publicAbilities={};
 for(const line of battle.log){
  const parts=line.split("|");
  if(parts[1]==="-ability")publicAbilities[parts[2]]=norm(parts[3]);
 }
 const ability=p=>{
  if(p.side===side)return p.ability;
  const opts=[...new Set(Object.values(p.species.abilities).map(norm))];
  return publicAbilities[String(p)]||(opts.length===1?opts[0]:"");
 };
 const speed=p=>{
  if(p.side===side)return p.getStat("spe");
  let v=(Math.floor((2*p.species.baseStats.spe+37)*p.level/100)+5)*stage(p.boosts.spe||0);
  if(p.status==="par")v=Math.max(1,Math.floor(v/4));
  const a=ability(p),w=battle.field.weather;
  if(a==="swiftswim"&&w==="raindance"||a==="chlorophyll"&&w==="sunnyday")v*=2;
  return v;
 };
 return rows.map(row=>{
  const [kind,slot]=row.action.split(" "), actor=kind==="switch"?side.pokemon[Number(slot)-1]:me;
  const extra={effective_speed_edge:bound((speed(actor)-speed(foe))/300)};
  for(const k of statNames)extra["foe_stage_"+k]=(foe.boosts[k]||0)/6;
  for(const k of statuses){extra["own_"+k]=Number(actor.status===k);extra["foe_"+k]=Number(foe.status===k)}
  if(kind==="move"){
   const m=dex.moves.get(side.activeRequest.active[0].moves[Number(slot)-1].id);
   const self=["self","allySide","allyTeam"].includes(m.target), field=["all","foeSide"].includes(m.target);
   extra.targets_self=Number(self);extra.targets_field=Number(field);extra.targets_foe=Number(!self&&!field);
   for(const w of weatherNames)extra["sets_"+w]=Number(norm(m.weather)===w);
   for(const k of statNames){
    extra["own_change_"+k]=((self?m.boosts?.[k]:0)||m.self?.boosts?.[k]||0)/6;
    extra["foe_change_"+k]=(!self?m.boosts?.[k]||0:0)/6;
   }
   for(const k of statuses)extra["causes_"+k]=Number(m.status===k);
   for(const t of types)extra["move_type_"+t.toLowerCase()]=Number(m.type===t);
   const ids={sets_spikes:"spikes",sets_reflect:"reflect",sets_lightscreen:"lightscreen",substitute:"substitute",rest:"rest",sleep_talk:"sleeptalk",taunt:"taunt",encore:"encore",disable:"disable",leech_seed:"leechseed",perish_song:"perishsong",baton_pass:"batonpass",destiny_bond:"destinybond",heal_bell:"healbell",safeguard:"safeguard",haze:"haze"};
   for(const [k,id] of Object.entries(ids))extra[k]=Number(m.id===id);
   extra.phaze=Number(Boolean(m.forceSwitch));extra.trap=Number(m.volatileStatus==="trapped"||m.volatileStatus==="partiallytrapped");
   const a=ability(foe),attack=m.category!=="Status";
   extra.known_immunity=Number(!self&&!field&&(
    (attack&&!dex.getImmunity(m.type,foe.species))||
    ((attack||m.id==="thunderwave")&&a==="levitate"&&m.type==="Ground")||
    (attack&&((a==="voltabsorb"&&m.type==="Electric")||(a==="waterabsorb"&&m.type==="Water")||(a==="flashfire"&&m.type==="Fire")||(a==="wonderguard"&&dex.getEffectiveness(m.type,foe.species)<=0)))||
    (m.status==="slp"&&["insomnia","vitalspirit"].includes(a))||
    (m.status==="brn"&&(a==="waterveil"||foe.species.types.includes("Fire")))||
    (m.status==="par"&&a==="limber")||
    (["psn","tox"].includes(m.status)&&(a==="immunity"||foe.species.types.some(t=>["Poison","Steel"].includes(t))))
   ));
  }
  return {action:row.action,x:[...row.x,...extraNames.map(n=>bound(extra[n]||0))]};
 });
}
module.exports={encode,names,legacyNames};

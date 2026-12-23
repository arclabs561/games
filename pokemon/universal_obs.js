// Fixed-schema observations for gen1–4 singles. Opponent facts come from reveals.
"use strict";
const types=["Normal","Fire","Water","Electric","Grass","Ice","Fighting","Poison","Ground","Flying","Psychic","Bug","Rock","Ghost","Dragon","Dark","Steel"];
const stats=["atk","def","spa","spd","spe"];
const statuses=["brn","par","slp","psn","tox","frz"];
const weather=["raindance","sunnyday","sandstorm","hail"];
const boostKeys=[...stats,"accuracy","evasion"];
const norm=v=>String(v||"").toLowerCase().replace(/[^a-z0-9]/g,"");
const bounded=v=>Number.isFinite(v)?Math.max(-1,Math.min(1,v)):0;
const hash=v=>{if(!v)return 0;let h=2166136261;for(const c of norm(v))h=Math.imul(h^c.charCodeAt(0),16777619);return (h>>>0)/4294967295};
const monNames=["present","species","hp","level","active","fainted","item","ability",...stats,...statuses,...types.map(t=>"type_"+t),...boostKeys.map(t=>"stage_"+t)];
const publicNames=["species","hp","level",...statuses,...types.map(t=>"type_"+t),...boostKeys.map(t=>"stage_"+t),"item","ability","revealed_1","revealed_2","revealed_3","revealed_4"];
const stateNames=["gen1","gen2","gen3","gen4","turn",...weather,"own_spikes","foe_spikes","own_rocks","foe_rocks",...Array.from({length:6},(_,i)=>monNames.map(n=>"own"+i+"_"+n)).flat(),...publicNames.map(n=>"foe_"+n)];
const actionNames=["move","switch","forced","slot","identity","power","accuracy","priority","physical","special","status","pp","stab","type_effectiveness","heal","drain","recoil","protect","rest","substitute","force_switch","pivot",...weather.map(w=>"sets_"+w),...statuses.map(s=>"causes_"+s),...boostKeys.map(s=>"self_boost_"+s),...boostKeys.map(s=>"target_boost_"+s),...types.map(t=>"type_"+t),...monNames.map(n=>"replacement_"+n)];
function own(p){
 if(!p)return monNames.map(()=>0);
 return [1,p.species.num/493,p.hp/p.maxhp,p.level/100,Number(p.isActive),Number(p.fainted),hash(p.item),hash(p.ability),
 ...stats.map(s=>p.getStat(s,false,true)/800),...statuses.map(s=>Number(p.status===s)),...types.map(t=>Number(p.types.includes(t))),...boostKeys.map(s=>(p.boosts[s]||0)/6)];
}
// The engine resolves suppressed weather privately. Policy estimates only see the display.
function publicWeather(side){
 const {gen,dex,field}=side.battle;
 return {battle:{gen,dex,field:{effectiveWeather:()=>field.weather}},active:side.active,
    pokemon:side.pokemon,sideConditions:side.sideConditions,foe:side.foe,activeRequest:side.activeRequest};
}
function encode(side){
 const b=side.battle;
 if(![1,2,3,4].includes(b.gen))throw Error("Universal observation supports generations 1–4");
 const req=side.activeRequest,foe=side.foe.active[0],me=side.active[0],dex=b.dex;
 const revealed={moves:[],item:"",ability:""};
 // Current active identity is public. Never inspect unrevealed reserve members.
 if(foe)for(const line of b.log){
  const f=line.split("|");if(f[2]!==String(foe))continue;
  if(f[1]==="move"&&!revealed.moves.includes(f[3]))revealed.moves.push(f[3]);
  if(f[1]==="-item")revealed.item=f[3];
  if(f[1]==="-enditem")revealed.item="";
  if(f[1]==="-ability")revealed.ability=f[3];
 }
 const fh=foe?(foe.hp?Math.max(1,Math.floor(48*foe.hp/foe.maxhp))/48:0):0;
 const pub=foe?[foe.species.num/493,fh,foe.level/100,...statuses.map(s=>Number(foe.status===s)),...types.map(t=>Number(foe.types.includes(t))),...boostKeys.map(s=>(foe.boosts[s]||0)/6),hash(revealed.item),hash(revealed.ability),...Array.from({length:4},(_,i)=>hash(revealed.moves[i]))]:publicNames.map(()=>0);
 const state=[...[1,2,3,4].map(g=>Number(b.gen===g)),b.turn/100,...weather.map(w=>Number(b.field.weather===w)),(side.sideConditions.spikes?.layers||0)/3,(side.foe.sideConditions.spikes?.layers||0)/3,Number(Boolean(side.sideConditions.stealthrock)),Number(Boolean(side.foe.sideConditions.stealthrock)),...Array.from({length:6},(_,i)=>own(side.pokemon[i])).flat(),...pub].map(bounded);
 const actions=[];
 if(!req||req.wait)return {state,actions};
 const forced=Boolean(req.forceSwitch?.some(Boolean));
 const empty=monNames.map(()=>0);
 function push(command,values,replacement=empty){
  const features=[...values,...replacement].map(bounded);
  if(features.length!==actionNames.length)throw Error("Action shape");
  actions.push({command,features});
 }
 if(!forced&&req.active?.[0])req.active[0].moves.forEach((r,i)=>{
  if(r.disabled||r.pp===0)return;
  const raw=dex.moves.get(r.id);
  const m=b.gen===3?require("./generation_policy_v2").resolved(publicWeather(side),raw):require("./generation_policy").resolved(publicWeather(side),raw);
  const self=m.target==="self";
  const ratio=a=>a?a[0]/a[1]:0;
  const eff=foe&&m.category!=="Status"?(m.id==="struggle"?1:dex.getImmunity(m.type,foe.species)?2**dex.getEffectiveness(m.type,foe.species):0):0;
  push("move "+(i+1),[1,0,0,(i+1)/6,hash(m.id),m.basePower/250,m.accuracy===true?1:Number(m.accuracy)/100,m.priority/6,Number(m.category==="Physical"),Number(m.category==="Special"),Number(m.category==="Status"),r.pp/64,Number(me.types.includes(m.type)),eff/4,ratio(m.heal),ratio(m.drain),ratio(m.recoil),Number(["protect","detect"].includes(m.id)),Number(m.id==="rest"),Number(m.id==="substitute"),Number(Boolean(m.forceSwitch)),Number(Boolean(m.selfSwitch)),...weather.map(w=>Number(norm(m.weather)===w)),...statuses.map(s=>Number(m.status===s)),...boostKeys.map(s=>((self?m.boosts?.[s]:m.self?.boosts?.[s])||0)/6),...boostKeys.map(s=>(!self?m.boosts?.[s]||0:0)/6),...types.map(t=>Number(m.type===t))]);
 });
 // Conservative use of public trapping uncertainty. An unavailable switch is never emitted.
 if(forced||req.active?.[0]&&!req.active[0].trapped&&!req.active[0].maybeTrapped){
  side.pokemon.forEach((p,i)=>{
   if(p.fainted||p.isActive)return;
   const fields=actionNames.slice(0,-monNames.length).map(()=>0);
   fields[1]=1;fields[2]=Number(forced);fields[3]=(i+1)/6;
   push("switch "+(i+1),fields,own(p));
  });
 }
 if(state.length!==stateNames.length)throw Error("State shape");
 return {state,actions};
}
module.exports={publicWeather,encode,stateNames,actionNames};

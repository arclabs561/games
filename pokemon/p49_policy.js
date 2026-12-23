"use strict";
// Fixed alternate heuristic. Decisions use own party and public opponent observations.
const base=require("./generation_policy");
const memory=new WeakMap();
const stage=n=>n>=0?(2+n)/2:2/(2-n);
function seen(side){
 let h=memory.get(side);
 if(!h){h={cursor:0,active:"",moves:new Map(),lastSwitch:-99};memory.set(side,h)}
 for(;h.cursor<side.battle.log.length;h.cursor++){
  const f=side.battle.log[h.cursor].split("|");
  if(!f[2]?.startsWith(side.foe.id+"a: "))continue;
  if(["switch","drag","replace"].includes(f[1]))h.active=f[2];
  if(f[1]==="move"){
   if(!h.moves.has(f[2]))h.moves.set(f[2],new Set());
   h.moves.get(f[2]).add(f[3]);
  }
 }
 return h;
}
function threats(side,h){
 return [...(h.moves.get(h.active)||[])].map(m=>side.battle.dex.moves.get(m)).filter(m=>m.category!=="Status"&&!["hiddenpower","weatherball"].includes(m.id));
}
function incoming(side,p,m){
 const b=side.battle,f=side.foe.active[0];
 if(!b.dex.getImmunity(m.type,p.getTypes()))return 0;
 const physical=m.category==="Physical",stat=physical?"atk":"spa",def=physical?"def":"spd";
 let hit=m.damage==="level"?f.level:typeof m.damage==="number"?m.damage:
 ((2*f.level/5+2)*m.basePower*base.prior(f,stat)*stage(f.boosts[stat]||0)/p.getStat(def,false,true)/50+2)*
 (f.getTypes().includes(m.type)?1.5:1)*2**b.dex.getEffectiveness(m.type,p.getTypes());
 if(!m.damage){
  if(side.sideConditions[physical?"reflect":"lightscreen"])hit*=.5;
  if(physical&&f.status==="brn")hit*=.5;
 }
 return hit;
}
function choose(side){
 const req=side.activeRequest,b=side.battle;
 if(!req||req.wait||req.teamPreview)return base.choose(side);
 const h=seen(side),known=threats(side,h),me=side.active[0],foe=side.foe.active[0];
 const risk=p=>Math.max(0,...known.map(m=>incoming(side,p,m)));
 const reserves=side.pokemon.map((p,i)=>({p,i})).filter(x=>!x.p.fainted&&!x.p.isActive).sort((a,z)=>(z.p.hp-risk(z.p))-(a.p.hp-risk(a.p))||a.i-z.i);
 if(req.forceSwitch)return reserves.length?"switch "+(reserves[0].i+1):base.choose(side);
 const moves=req.active[0].moves;
 if(moves.length===1&&["recharge","struggle"].includes(moves[0].id))return "move 1";
 const legal=moves.map((m,i)=>({m:b.dex.moves.get(m.id),i,ok:!m.disabled&&m.pp!==0})).filter(x=>x.ok);
 if(!legal.length)return base.choose(side);
 const hit=risk(me),hp=base.prior(foe,"hp")*Math.ceil(100*foe.hp/foe.maxhp)/100;
 const attack=Math.max(0,...legal.filter(x=>x.m.category!=="Status").map(x=>base.score(side,x.m)));
 if(known.length&&hit>=me.hp&&attack<hp&&reserves.length&&b.turn-h.lastSwitch>2&&!req.active[0].trapped&&!req.active[0].maybeTrapped&&!me.trapped&&risk(reserves[0].p)<reserves[0].p.hp/2){
  h.lastSwitch=b.turn;return "switch "+(reserves[0].i+1);
 }
 const faster=me.getStat("spe",false,true)>base.prior(foe,"spe")*stage(foe.boosts.spe||0);
 const recovery=legal.find(x=>x.m.heal&&me.hp<.55*me.maxhp&&hit<me.hp);
 if(recovery)return "move "+(recovery.i+1);
 for(const x of legal){
  const m=x.m;
  if(!known.length||hit*3>=me.hp||attack>=hp)continue;
  if(["reflect","lightscreen"].includes(m.id)&&!side.sideConditions[m.id]&&known.some(y=>y.category===(m.id==="reflect"?"Physical":"Special")))return "move "+(x.i+1);
  if(m.category==="Status"&&m.target==="self"&&m.boosts&&Object.entries(m.boosts).some(([s,v])=>v>0&&me.boosts[s]<2&&(s==="atk"?legal.some(z=>z.m.category==="Physical"):s==="spa"?legal.some(z=>z.m.category==="Special"):s==="spe"?!faster:false)))return "move "+(x.i+1);
  if(m.status&&!foe.status&&!foe.volatiles.substitute&&!foe.side.sideConditions.safeguard&&b.dex.getImmunity(m.status,foe.getTypes())&&b.dex.getImmunity(m.type,foe.getTypes())&&((m.status==="par"&&!faster)||(["tox","psn"].includes(m.status)&&hp>attack*2)))return "move "+(x.i+1);
 }
 return base.choose(side);
}
module.exports={choose,incoming};

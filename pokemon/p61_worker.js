"use strict";
// Ten ordinal weights, all zero exactly preserves V2 choices.
// 0 immunity, 1 KO, 2 explosion cost, 3 switching, 4 failed-repeat cost,
// 5 recovery, 6 setup, 7 status, 8 accuracy, 9 excess-damage cost.
// All diagnostic opportunities and KO/waste counters are estimates.
const {play}=require("./p46");
const v=require("./generation_policy_v2"),g=require("./generation_policy");
function category(m){
 if(m.selfdestruct)return "explosion";
 if(m.heal||m.id==="rest")return "recovery";
 if(m.category==="Status")return m.boosts&&m.target==="self"?"setup":"status";
 return "attack";
}
const observation=require("./universal_obs");
function publicWeather(fn){return side=>fn(observation.publicWeather(side));}
function controller(weights,stats){
 let last=null,cursor=0;
 const add=(k,n=1)=>{stats[k]=(stats[k]||0)+n};
 return original=>{
 const side=observation.publicWeather(original);
 const log=original.battle.log;
 let failed=false;
 for(const line of log.slice(cursor)){
  if(typeof line!=="string")continue;
  if(line.startsWith("|-miss|"+original.id)){add("observed_misses");failed=true}
  if((line.startsWith("|-fail|"+original.id))||
    (line.startsWith("|-immune|"+original.foe.id)&&last)){add("observed_failures");failed=true}
 }
 cursor=log.length;
 const baseline=v.choose(side),req=side.activeRequest;
 if(!baseline)return baseline;
 if(req.forceSwitch){add("forced_switch");return baseline}
 if(!req.active)return baseline;
 const me=side.active[0],foe=side.foe.active[0],active=req.active[0],dex=side.battle.dex;
 const opts=active.moves.map((m,i)=>({m:dex.moves.get(m.id),i,request:m})).filter(x=>!x.request.disabled&&x.request.pp>0);
 if(!opts.length)return baseline;
 add("decisions");
 const hp=(foe.species.name==="Shedinja"?1:v.prior(foe,"hp"))*Math.max(1,Math.floor(48*foe.hp/foe.maxhp))/48;
 const options=opts.map(o=>{
  const m=v.resolved(side,o.m),kind=category(m),base=v.score(side,o.m);
  const accuracy=m.accuracy===true?1:m.accuracy/100;
  const damaging=m.category!=="Status",ko=damaging&&base>=hp;
  const repeat=failed&&last&&last.me===me&&last.foe===foe&&last.id===m.id;
  let score=base;
  if(damaging&&v.immune(side,m))score-=weights[0]*40;
  if(ko)score+=weights[1]*30;
  if(kind==="explosion")score-=weights[2]*30*(me.hp/me.maxhp);
  if(repeat)score-=weights[4]*30;
  if(kind==="recovery"&&me.hp<me.maxhp*.7)score+=weights[5]*20*(1-me.hp/me.maxhp);
  if(kind==="setup"&&base>0)score+=weights[6]*15;
  if(kind==="status"&&base>0)score+=weights[7]*15;
  if(damaging)score+=weights[8]*20*(accuracy-1);
  if(damaging)score-=weights[9]*Math.max(0,base-hp)*.2;
  return {...o,m,kind,base,ko,repeat,score};
 });
 for(const kind of new Set(options.map(o=>o.kind)))add("available_"+kind);
 if(options.some(o=>o.ko))add("estimated_ko_opportunity");
 let chosen=options.reduce((a,b)=>b.score>a.score?b:a),action="move "+(chosen.i+1);
 if(weights.every(x=>x===0)){action=baseline;chosen=options.find(o=>"move "+(o.i+1)===baseline)||chosen}
 if(weights[3]&&!active.trapped&&!active.maybeTrapped&&options.every(o=>o.base<=weights[3]*2)&&!(last&&last.switched)){
  const eligible=side.pokemon.map((p,i)=>({p,i})).filter(({p})=>!p.isActive&&!p.fainted&&p.hp>0);
  let best=null;
  for(const candidate of eligible){
   const proxy=Object.create(side);proxy.active=[candidate.p];
   const value=Math.max(0,...candidate.p.moveSlots.filter(m=>m.pp>0).map(m=>v.score(proxy,dex.moves.get(m.id))));
   if(!best||value>best.value)best={...candidate,value};
  }
  if(best&&best.value>chosen.base+10){
   action="switch "+(best.i+1);add("voluntary_switch");
   if(side.sideConditions.spikes&&!best.p.types.includes("Flying")&&best.p.ability!=="levitate")add("switch_into_spikes");
  }
 }
 if(action!==baseline)add("changes_v2");
 if(action.startsWith("move")){
  add("chosen_"+chosen.kind);add("move_"+chosen.m.id);
  if(chosen.repeat)add("repeated_failed_choice");
  if(!chosen.ko&&options.some(o=>o.ko))add("estimated_missed_ko");
  if(chosen.base>hp)add("estimated_damage_waste",Math.round(chosen.base-hp));
 }
 last={me,foe,id:chosen.m.id,switched:action.startsWith("switch")};
 return action;
 };
}
function run(q){
 if(!Array.isArray(q.policy)||q.policy.length!==10||q.policy.some(x=>!Number.isInteger(x)||x<0||x>4))throw Error("Invalid ten-gene policy");
 if(!["G","V"].includes(q.opponent))throw Error("Unknown opponent");
 return q.games.map(game=>{
  if(game.gen!==3)throw Error("Gen III required");
  const stats={},agent=controller(q.policy,stats),opponent=publicWeather(q.opponent==="G"?g.choose:v.choose);
  const reverse=!!game.reverse;
  const result=play({...game,team:reverse?game.rival:game.team,rival:reverse?game.team:game.rival,reportWinner:true},reverse?[opponent,agent]:[agent,opponent]);
  const outcome=result.cap?"C":!result.winner?"D":result.winner===(reverse?"p2":"p1")?"W":"L";
  return {outcome,stats};
 });
}
if(require.main===module)require("readline").createInterface({input:process.stdin}).on("line",line=>console.log(JSON.stringify(run(JSON.parse(line)))));
module.exports={run,controller,publicWeather,category};

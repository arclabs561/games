'use strict';
const {Battle,Dex,TeamValidator}=require(process.argv[2]);
const scripts=require('./emerald_script'),tables=scripts.load(process.argv[3]),dex=Dex.mod('gen3');
class Frontier extends Battle {calculatePP(move){return move.pp;}start(){for(const s of this.sides)for(const p of s.pokemon)p.ppUps.fill(0);super.start();}}
let battle=null,aiSeed=0,cursor=0,pending=null;
const rng=()=> (aiSeed=(Math.imul(1664525,aiSeed)+1013904223)>>>0)/4294967296;
function choices(){
 const side=battle.p1,req=side.activeRequest,me=side.active[0],out=[];
 if(!req||req.wait||battle.ended)return out;
 const forced=!!req.forceSwitch?.[0];
 if(!forced){
  const active=req.active[0];
  active.moves.forEach((m,i)=>{if(!m.disabled&&m.pp!==0){const move=dex.moves.get(m.id);out.push({command:'move '+(i+1),label:m.move,pp:m.pp,maxpp:m.maxpp,type:move.type,description:move.shortDesc||move.desc});}});
  if(!out.length)out.push({command:'move 1',label:'Struggle',description:'No usable move remains.'});
 }
 if(forced||(!req.active[0].trapped&&!me.trapped))side.pokemon.forEach((p,i)=>{if(!p.fainted&&!p.isActive)out.push({command:'switch '+(i+1),label:'Switch to '+p.species.name});});
 return out;
}
function publicLog(){
 const lines=[];
 while(cursor<battle.log.length){let line=battle.log[cursor++];
  if(line.startsWith('|split|')){const side=line.split('|')[2];const own=battle.log[cursor++],shared=battle.log[cursor++];line=side==='p1'?own:shared;}
  if(!line.startsWith('|t:')&&!line.startsWith('|debug|'))lines.push(line);
 }return lines;
}
function state(error){
 const foe=battle.p2.active[0];
 const result={ended:!!battle.ended,winner:battle.winner||'',turn:battle.turn,weather:battle.field.weather,log:publicLog(),
 own:battle.p1.pokemon.map(p=>({species:p.species.name,level:p.level,hp:p.hp,maxhp:p.maxhp,status:p.status,active:p.isActive,fainted:p.fainted,boosts:{...p.boosts},moves:p.moveSlots.map(m=>({name:m.move,pp:m.pp,maxpp:m.maxpp,type:dex.moves.get(m.id).type}))})),
 foe:foe?{species:foe.species.name,level:foe.level,hpPercent:Math.ceil(100*foe.hp/foe.maxhp),status:foe.status,boosts:{...foe.boosts}}:null,choices:choices()};
 if(error)result.error=error;return result;
}
function opponent(){
 let command=scripts.choose(tables,battle.p2,rng,{remember:true});
 const seen=new Set();
 while(command&&!battle.p2.choose(command)){
  if(seen.has(command)||!battle.p2.choice.error.includes('disabled'))throw Error(battle.p2.choice.error);
  seen.add(command);command=scripts.choose(tables,battle.p2,rng,{remember:true});
 }
}
function advance(){
 while(!battle.ended){
  if(battle.turn>1000)throw Error('Turn cap reached');
  if(choices().length){pending=scripts.choose(tables,battle.p2,rng,{remember:true});return;}
  opponent();if(!battle.allChoicesDone())throw Error('No available human action');battle.commitChoices();
 }
}
function handle(q){
 if(q.start){
  if(battle)battle.destroy();
  const g=q.start;
  const validator=new TeamValidator({...Dex.formats.get('gen3customgame'),ruleset:['Obtainable','Max Level = 50']});
  const problems=validator.validateTeam(structuredClone(g.team));if(problems)throw Error(problems.join(' / '));
  aiSeed=g.aiSeed;cursor=0;pending=null;
  battle=new Frontier({formatid:'gen3customgame',seed:g.seed,p1:{name:'p1',team:structuredClone(g.team)},p2:{name:'p2',team:structuredClone(g.rival)}});
  battle.emeraldBar=true;advance();return state();
 }
 if(!battle)throw Error('Start a battle first');
 if(battle.ended)return state('Battle has ended');
 if(!choices().some(c=>c.command===q.choice))return state('Choose an available action');
 if(!battle.p1.choose(q.choice))return state(battle.p1.choice.error);
 if(pending&&!battle.p2.choose(pending)){opponent();}
 pending=null;
 if(!battle.allChoicesDone())throw Error('Incomplete simultaneous choices');
 battle.commitChoices();advance();return state();
}
require('readline').createInterface({input:process.stdin}).on('line',line=>{try{console.log(JSON.stringify(handle(JSON.parse(line))));}catch(e){console.log(JSON.stringify({error:e.message,ended:!!battle?.ended}));}});

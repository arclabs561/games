"use strict";
// Source-driven Palace singles. Voluntary switches and doubles are outside this adapter.
const fs=require('node:fs'),path=require('node:path');
const ai=require('./emerald_script');
const id=s=>s.toLowerCase().replace(/[^a-z0-9]/g,'');
function load(root){
 const script=fs.readFileSync(path.join(root,'src/battle_script_commands.c'),'utf8');
 const natures={};
 for(const m of script.matchAll(/\[NATURE_(\w+)\]\s*=\s*PALACE_STYLE\((\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)/g))natures[id(m[1])]=m.slice(2).map(Number);
 const data=fs.readFileSync(path.join(root,'src/data/battle_moves.h'),'utf8'),groups={};
 for(const m of data.matchAll(/\[MOVE_(\w+)\]\s*=\s*\{([^}]+)\}/g)){
  const power=/\.power\s*=\s*(\d+)/.exec(m[2]),target=/\.target\s*=\s*MOVE_TARGET_(\w+)/.exec(m[2]);
  if(!power||!target)continue;
  groups[id(m[1])]=target[1]==='USER'?1:['DEPENDS','OPPONENTS_FIELD'].includes(target[1])?2:Number(power[1])===0?2:0;
 }
 for(const [a,b] of Object.entries({highjumpkick:'hijumpkick',feintattack:'faintattack',visegrip:'vicegrip',smellingsalts:'smellingsalt'}))groups[a]=groups[b];
 if(Object.keys(natures).length!==25)throw Error('Missing nature table');
 return {natures,groups,ai:ai.load(root)};
}
function select(tables,side,rng,low){
 const req=side.activeRequest;
 if(!req||req.wait)return {choice:null};
 if(req.forceSwitch){const slot=side.pokemon.findIndex(p=>!p.fainted&&!p.isActive);return {choice:'switch '+(slot+1)};}
 const mon=side.active[0];
 if(mon.hp>0&&mon.hp<=Math.floor(mon.maxhp/2)&&mon.status!=='slp')low.add(mon);
 const weights=tables.natures[id(mon.set.nature||'Hardy')];
 if(!weights)throw Error('Unknown nature');
 const offset=low.has(mon)?2:0,roll=Math.floor(rng()*100);
 const group=roll<weights[offset]?0:roll<weights[offset]+weights[offset+1]?1:2;
 const legal=req.active[0].moves.flatMap((m,i)=>!m.disabled&&m.pp!==0?[{i,group:tables.groups[id(m.id)]}]:[]);
 if(!legal.length)return {choice:'move 1',group};
 let options=legal.filter(m=>m.group===group),unable=false;
 if(options.length){
  const scores=ai.scores(tables.ai,side,rng),best=Math.max(...options.map(m=>scores[m.i]));
  options=options.filter(m=>scores[m.i]===best);
 }else{
  const multiple=[0,1].filter(g=>legal.filter(m=>m.group===g).length>=2);
  options=multiple.length===1?legal.filter(m=>m.group===multiple[0]):legal;
  unable=rng()>=0.5;
 }
 return {choice:'move '+(options[Math.floor(rng()*options.length)].i+1),group,unable,low:low.has(mon)};
}
function run(Battle,game){
 if(!game.root)throw Error('Palace requires root pointing to pinned Emerald source');
 const tables=load(game.root),low=new WeakSet(),blocked=new WeakSet();let state=game.aiSeed>>>0;
 const rng=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
 class Palace extends Battle{
  calculatePP(move){return move.pp;}
  start(){for(const side of this.sides)for(const mon of side.pokemon)mon.ppUps.fill(0);super.start();}
  runAction(action){if(action.choice==='move'&&blocked.has(action.pokemon)){blocked.delete(action.pokemon);this.add('cant',action.pokemon,'Palace');return;}return super.runAction(action);}
 }
 const b=new Palace({formatid:'gen3customgame',seed:game.seed,p1:{name:'p1',team:structuredClone(game.team)},p2:{name:'p2',team:structuredClone(game.rival)}}),commands=[],decisions=[];
 try{
  while(!b.ended&&b.turn<=300){
   if(commands.length>1200)throw Error('Palace request cap');
   const choices=b.sides.map(side=>select(tables,side,rng,low));decisions.push(choices);commands.push(choices.map(c=>c.choice));
   for(let i=0;i<2;i++){const c=choices[i];if(c.unable)blocked.add(b.sides[i].active[0]);if(c.choice&&!b.sides[i].choose(c.choice))throw Error(b.sides[i].choice.error);}
   if(!b.allChoicesDone())throw Error('Incomplete Palace choices');b.commitChoices();
  }
  return {winner:b.winner||'',turn:b.turn,capped:!b.ended,commands,decisions,log:b.log.filter(v=>!v.startsWith('|t:')),limits:['No voluntary switching','Independent controller RNG, not cartridge shared RNG','Existing trainer script scoring approximation','Temperament checked at decision boundaries']};
 }finally{b.destroy();}
}
module.exports={load,select,run};

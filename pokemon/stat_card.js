"use strict";
const {Battle}=require(process.argv[2]);
function cards(gen,team){
 const b=new Battle({formatid:'gen'+gen+'customgame',p1:{team:structuredClone(team)}});
 try{
  if(b.started)throw Error('Unexpected battle start');
  return b.p1.pokemon.map(p=>{
   const stats={...p.baseStoredStats};
   if(gen===1){stats.spc=stats.spa;delete stats.spa;delete stats.spd;}
   const dvs=gen<=2?Object.fromEntries(Object.entries(p.set.ivs).map(([k,v])=>[k,Math.floor(v/2)])):null;
   if(gen===1){dvs.spc=dvs.spa;delete dvs.spa;delete dvs.spd;}
   return {species:p.species.name,level:p.level,stats,types:p.species.types,moveInfo:p.set.moves.map(m=>{const move=b.dex.moves.get(m);return {type:move.type,category:move.category,pp:move.pp}}),moves:p.set.moves.map(m=>b.dex.moves.get(m).name),ivs:p.set.ivs,evs:p.set.evs,dvs,training_model:gen<=2?'stat-experience bridge':'EV allocation'};
  });
 }finally{b.destroy()}
}
require('readline').createInterface({input:process.stdin}).on('line',line=>{const rows=JSON.parse(line);console.log(JSON.stringify(rows.map(r=>({generation:r.generation,seed:r.seed,arms:Object.fromEntries(Object.entries(r.teams).map(([k,t])=>[k,cards(r.generation,t)]))}))));});

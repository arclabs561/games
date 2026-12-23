'use strict';
const {Battle,Dex,TeamValidator}=require(process.argv[2]);
const dex=Dex.mod('gen3');
const format={...Dex.formats.get('gen3customgame'),name:'P26 doubles',gameType:'doubles',ruleset:['Obtainable','Species Clause']};
const validator=new TeamValidator(format);
function valid(t){return new Set(t.map(m=>dex.items.get(m.item||'').id).filter(Boolean)).size===t.filter(m=>m.item).length && t.length===4 && t.every(m=>m.level===100 && ![150,151,249,250,251,382,383,384,385,386].includes(dex.species.get(m.species).num)) && !validator.validateTeam(structuredClone(t));}
function power(move,user,target){
 if(!target || target.fainted || !dex.getImmunity(move.type,target))return 0;
 return (move.basePower||0)*(move.accuracy===true?1:move.accuracy/100)*(user.hasType(move.type)?1.5:1)*2**dex.getEffectiveness(move.type,target);
}
function choose(side){
 if(side.requestState!=='move'){side.autoChoose();return 0;}
 let fallback=0;
 while(!side.isChoiceDone()){
  const slot=side.getChoiceIndex(),mon=side.active[slot];
  if(!mon || mon.fainted){side.chooseMove();continue;}
  const req=side.activeRequest.active[slot];
  const options=[];
  req.moves.forEach((m,i)=>{
   if(m.disabled)return;
   const move=dex.moves.get(m.id);
   if(side.battle.actions.targetTypeChoices(m.target)){
    side.foe.active.forEach((target,j)=>{
     if(target && !target.fainted && side.battle.validTargetLoc(j+1,mon,m.target))options.push({i,target:j+1,score:power(move,mon,target)});
    });
   }else{
    let score=0;
    if(['allAdjacent','allAdjacentFoes'].includes(m.target)){
     score=side.foe.active.reduce((s,t)=>s+power(move,mon,t),0);
     if(m.target==='allAdjacent')score-=side.active.reduce((s,t)=>s+(t===mon?0:power(move,mon,t)),0);
    }
    options.push({i,target:0,score});
   }
  });
  options.sort((a,b)=>b.score-a.score);
  const best=options[0];
  if(!best || !side.chooseMove(String(best.i+1),best.target)){
   fallback++;
   if(!side.chooseMove())throw Error(side.choice.error);
  }
 }
 return fallback;
}
function play(q){
 if(!valid(q.team)||!valid(q.rival))throw Error('Invalid doubles party');
 const b=new Battle({format,seed:q.seed,p1:{name:'p1',team:q.team},p2:{name:'p2',team:q.rival}});
 let fallback=0;
 try{
  while(!b.ended && b.turn<=300){for(const s of b.sides)fallback+=choose(s);if(!b.allChoicesDone())throw Error('Missing choices');b.commitChoices();}
  return {winner:b.winner,turn:b.turn,capped:!b.ended,fallback,active:b.sides.map(s=>s.active.length),...(q.trace?{log:b.log.filter(l=>!l.startsWith('|t:'))}:{})};
 }finally{b.destroy();}
}
require('node:readline').createInterface({input:process.stdin}).on('line',line=>{const q=JSON.parse(line);console.log(JSON.stringify(q.check?q.check.map(valid):q.games.map(play)));});

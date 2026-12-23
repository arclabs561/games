"use strict";
const player = require('./emerald_player');
const script = require('./emerald_script');
const approximate = require('./emerald_ai');

function run(Battle, game) {
  const original = structuredClone(game.team);
  const alive = original.map((m,i)=>({m,i})).filter(({m})=>m.hp !== 0);
  if (!alive.length) return {winner:'p2',turn:0,capped:false,party:original,commands:[]};
  const b = new Battle({formatid:'gen3customgame',seed:game.seed,
    p1:{name:'p1',team:alive.map(({m})=>structuredClone(m))},
    p2:{name:'p2',team:structuredClone(game.rival)}});
  const objects = b.p1.pokemon.slice();
  const tables = game.root && script.load(game.root);
  let state = game.aiSeed >>> 0;
  const rng = ()=> (state=(Math.imul(1664525,state)+1013904223)>>>0)/4294967296;
  const commands=[];
  try {
    for(let i=0;i<objects.length;i++) {
      const p=objects[i], m=alive[i].m;
      if(m.maxhp !== undefined && m.maxhp !== p.maxhp) throw Error('Endurance maximum HP changed');
      if(m.hp !== undefined) {
        if(!Number.isInteger(m.hp)||m.hp<1||m.hp>p.maxhp) throw Error('Invalid endurance HP');
        p.hp=m.hp;
      }
      if(m.status) {
        if(!['brn','par','psn','tox','slp','frz'].includes(m.status)) throw Error('Invalid endurance status');
        p.setStatus(m.status,p);
        if(p.status!==m.status) throw Error('Cannot restore endurance status');
        if(m.status==='slp' && m.sleepTurns !== undefined) {
          if(!Number.isInteger(m.sleepTurns)||m.sleepTurns<1||m.sleepTurns>7) throw Error('Invalid sleep counter');
          p.statusState.time=m.sleepTurns;
          p.statusState.startTime=m.sleepTurns;
        }
      }
      if(m.pp !== undefined) {
        if(!Array.isArray(m.pp)||m.pp.length!==p.moveSlots.length) throw Error('Invalid PP slots');
        m.pp.forEach((n,j)=>{
          if(!Number.isInteger(n)||n<0||n>p.moveSlots[j].maxpp) throw Error('Invalid endurance PP');
          p.moveSlots[j].pp=n;
        });
      }
    }
    b.emeraldBar=true;
    b.makeRequest('move');
    while(!b.ended && b.turn<=1000 && commands.length<4000) {
      const choices=[player.choose(b.p1,{remember:true,dynamicMoves:game.dynamicMoves}),tables?script.choose(tables,b.p2,rng,{remember:true}):approximate.choose(b.p2,rng,game.trainer)];
      commands.push(choices);
      choices.forEach((c,i)=>{if(c && !b.sides[i].choose(c)) throw Error(b.sides[i].choice.error)});
      if(!b.allChoicesDone()) throw Error('Missing endurance action');
      b.commitChoices();
    }
    const party=original;
    objects.forEach((p,i)=>{
      party[alive[i].i]={...original[alive[i].i],hp:p.hp,maxhp:p.maxhp,status:p.status,
        pp:p.baseMoveSlots.map(m=>m.pp),maxpp:p.baseMoveSlots.map(m=>m.maxpp),item:p.item ? b.dex.items.get(p.item).name : ''};
      if(p.status==='slp') party[alive[i].i].sleepTurns=p.statusState.time;
      else delete party[alive[i].i].sleepTurns;
    });
    return {winner:b.winner||'',turn:b.turn,capped:!b.ended||b.turn>1000,party,commands,
      log:b.log.filter(s=>!s.startsWith('|t:')),
      limitations:['Singles only. Fainted members do not occupy battle slots. Persistent state is restored after initial switch-in effects.']};
  } finally {b.destroy()}
}
module.exports={run};

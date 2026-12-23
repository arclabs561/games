"use strict";
// Arena prototype. Mind and Body follow battle_arena.c. Skill is reconstructed
// from Showdown events and lacks cartridge failure-message penalties.
const player=require('./emerald_player');
const opponent=require('./emerald_ai');
function mind(move) {
  if(['protect','detect','endure','fakeout'].includes(move.id))return -1;
  if(['counter','mirrorcoat','bide'].includes(move.id))return 0;
  return move.category==='Status'?0:1;
}
function verdict(mindPoints,skill,start,hp) {
  const body=hp.map((h,i)=>Math.floor(h*100/start[i]));
  const total=[0,0];
  for(const pair of [mindPoints,skill,body]) {
    if(pair[0]===pair[1]){total[0]++;total[1]++;}
    else total[pair[0]>pair[1]?0:1]+=2;
  }
  return {mind:mindPoints.slice(),skill:skill.slice(),body,total};
}
function run(Battle,game) {
  const b=new Battle({formatid:'gen3customgame',seed:game.seed,p1:{name:'p1',team:structuredClone(game.team)},p2:{name:'p2',team:structuredClone(game.rival)}});
  let state=game.aiSeed>>>0, pair=[],start=[],round=0,mp=[0,0],sp=[0,0];
  const rng=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
  const commands=[],judgments=[];
  // Emerald adds Mind in HandleAction_UseMove before sleep/paralysis checks.
  // Showdown calls runMove only after checking that the actor is alive and active.
  const runMove=b.actions.runMove.bind(b.actions);
  b.actions.runMove=(move,mon,target,options)=>{
    if(!options?.externalMove) mp[mon.side.n]+=mind(b.dex.moves.get(move));
    return runMove(move,mon,target,options);
  };
  try {
    while(!b.ended&&commands.length<100) {
      const active=b.sides.map(s=>s.active[0]);
      if(active.some((p,i)=>p!==pair[i])){pair=active;start=active.map(p=>p.hp);round=0;mp=[0,0];sp=[0,0];}
      let moving=true;
      const choices=b.sides.map((side,i)=>{
        const req=side.activeRequest;
        if(!req||req.wait){moving=false;return null;}
        if(req.forceSwitch){moving=false;const index=side.pokemon.findIndex(p=>!p.fainted&&!p.isActive);return 'switch '+(index+1);}
        req.active[0].trapped=true;
        side.active[0].trapped=true;
        let choice=i?opponent.choose(side,rng,game.trainer):player.choose(side,{dynamicMoves:game.dynamicMoves});
        if(choice?.startsWith('switch ')) {
          const index=req.active[0].moves.findIndex(m=>!m.disabled&&m.pp>0);
          choice='move '+(Math.max(0,index)+1);
        }
        return choice;
      });
      const cursor=b.log.length;
      commands.push(choices);
      for(let i=0;i<2;i++)if(choices[i]&&!b.sides[i].choose(choices[i]))throw Error('Arena rejected '+choices[i]);
      b.commitChoices();
      if(!moving)continue;
      let actor=-1;
      for(const line of b.log.slice(cursor)) {
        const f=line.split('|');
        if(f[1]==='move'){
          actor=f[2].startsWith('p1')?0:1;
          sp[actor]++;
        } else if(actor>=0) {
          if(f[1]==='-supereffective')sp[actor]++;
          if(f[1]==='-resisted')sp[actor]-=2;
          if(['-miss','-immune','-fail'].includes(f[1]))sp[actor]-=3;
        }
      }
      round++;
      if(!b.ended&&round===3&&pair.every(p=>!p.fainted)){
        const judged=verdict(mp,sp,start,pair.map(p=>p.hp));
        judgments.push({...judged,turn:b.turn-1});
        const [a,c]=judged.total;
        for(let i=0;i<2;i++)if(a===c||(i===0?a<c:c<a))pair[i].faint();
        b.resolveFaints();
        if(!b.ended){b.checkFainted();b.makeRequest('switch');}
      }
    }
    return {winner:b.winner||'',turn:b.turn,capped:!b.ended,commands,judgments,log:b.log.filter(l=>!l.startsWith('|t:')),fidelity:'prototype: event-derived Skill; PP supplied by Battle class (base PP in Frontier worker); approximate trainer; switching moves and phazing unverified'};
  }finally{b.destroy();}
}
module.exports={run,mind,verdict};

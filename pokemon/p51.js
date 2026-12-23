'use strict';
const {Dex,Teams,TeamValidator}=require(process.argv[2]),old=require('./p46');
function prepare(q){const dex=Dex.mod('gen'+q.gen),v=new TeamValidator({...Dex.formats.get('gen'+q.gen+'customgame'),ruleset:['Obtainable']}),moves={};for(let i=0;i<1200;i++)for(const m of Teams.generate('gen'+q.gen+'randombattle',{seed:[51,q.gen,i,1]})){if(!moves[m.species])moves[m.species]=new Set();for(const x of m.moves)if(!x.startsWith('hiddenpower'))moves[m.species].add(x)}
const pool=old.pool({gen:q.gen,seed:51000,phase:q.gen}),rows=[];
for(const [seed,team] of q.teams.entries()){
 const variants=[],draw=old.random(51000+q.gen*100+seed);function add(slot,kind,mon){let t=structuredClone(team);t[slot]=mon;try{old.valid(t)}catch{return}if(v.validateTeam(structuredClone(t)))return;variants.push({slot,kind,team:t});}
 for(let slot=0;slot<3;slot++){
  for(let k=0;k<12;k++){const m=structuredClone(team[slot]);m.ivs=old.specimenIVs(q.gen,draw);add(slot,'ivs',m)}
  let options=[];for(let k=0;k<4;k++)for(const move of [...(moves[team[slot].species]||[])].sort()){if(team[slot].moves.includes(move))continue;const m=structuredClone(team[slot]);m.moves[k]=move;const before=variants.length;add(slot,'move',m);if(variants.length>before)options.push(variants.pop())}
  for(let k=options.length-1;k>0;k--){const j=draw()%(k+1);[options[j],options[k]]=[options[k],options[j]]}variants.push(...options.slice(0,8));
  let choices=pool.filter(m=>!team.some(t=>t.species===m.species));for(let k=choices.length-1;k>0;k--){const j=draw()%(k+1);[choices[j],choices[k]]=[choices[k],choices[j]]}let n=0;for(const m of choices){const before=variants.length;add(slot,'species',m);if(variants.length>before&&++n===8)break;}
 }
 rows.push({generation:q.gen,seed,team,variants});}
return {rows,pool};}
require('readline').createInterface({input:process.stdin}).on('line',s=>{const q=JSON.parse(s);console.log(JSON.stringify(q.prepare?prepare(q):q.games.map(g=>old.play(g))))});

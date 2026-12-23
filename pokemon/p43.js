'use strict';
const {Battle,Dex,Teams,TeamValidator}=require(process.argv[2]);
const choose=require('./generation_policy').choose;
const banned=new Set([150,151,249,250,251,382,383,384,385,386,483,484,487,489,490,491,492,493]);
function pool(q){const dex=Dex.mod('gen'+q.gen),v=new TeamValidator({...Dex.formats.get('gen'+q.gen+'customgame'),ruleset:['Obtainable']});let result=[];
for(let k=0;result.length<48&&k<100;k++)for(const m of Teams.generate('gen'+q.gen+'randombattle',{seed:[q.seed, q.phase, k,43]})){
if(banned.has(dex.species.get(m.species).num)||m.moves.some(x=>x.startsWith('hiddenpower')))continue;
m.level=100;let s=(q.seed*1337+q.phase*1907+k*131+result.length)>>>0;for(const key of Object.keys(m.ivs)){s=(Math.imul(s,1664525)+1013904223)>>>0;m.ivs[key]=(s>>>24)%31;if(q.gen<=2)m.ivs[key]&=30;}
if(q.gen<=2){m.ivs.spd=m.ivs.spa;m.ivs.hp=2*((((m.ivs.atk/2)&1)<<3)|(((m.ivs.def/2)&1)<<2)|(((m.ivs.spe/2)&1)<<1)|((m.ivs.spa/2)&1));}
if(!v.validateTeam([structuredClone(m)]))result.push(m);
}if(result.length<48)throw Error('Insufficient pool');return result.slice(0,48);}
function play(q){const b=new Battle({formatid:'gen'+q.gen+'customgame',seed:q.seed,p1:{name:'p1',team:structuredClone(q.team)},p2:{name:'p2',team:structuredClone(q.rival)}});try{let n=0;while(!b.ended&&b.turn<=200&&n++<800){for(const side of b.sides){let c=choose(side);if(c&&!side.choose(c))throw Error(side.choice.error);}if(!b.allChoicesDone())throw Error('Missing choice');b.commitChoices();}return {win:Number(b.ended&&b.turn<=200&&b.winner==='p1'),cap:Number(!b.ended||b.turn>200)};}finally{b.destroy();}}
require('readline').createInterface({input:process.stdin}).on('line',l=>{const q=JSON.parse(l);console.log(JSON.stringify(q.pool?pool(q):q.games.map(play)));});

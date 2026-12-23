'use strict';
const {Battle,Dex,Teams,TeamValidator}=require(process.argv[2]);
const choose=require('./generation_policy').choose;
const banned=new Set([150,151,249,250,251,382,383,384,385,386,483,484,487,489,490,491,492,493]);
function random(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s>>>16;};}
function specimenIVs(gen,draw){const keys=['hp','atk','def','spa','spd','spe'];let ivs={};
if(gen<=2){for(const k of ['atk','def','spe','spa'])ivs[k]=2*(draw()&15);ivs.spd=ivs.spa;ivs.hp=2*((((ivs.atk/2)&1)<<3)|(((ivs.def/2)&1)<<2)|(((ivs.spe/2)&1)<<1)|((ivs.spa/2)&1));}
else for(const k of keys)ivs[k]=draw()&31;
return ivs;}
function pool(q){const dex=Dex.mod('gen'+q.gen),v=new TeamValidator({...Dex.formats.get('gen'+q.gen+'customgame'),ruleset:['Obtainable']});let result=[];const draw=random(q.seed*1337+q.phase*1907);
for(let k=0;result.length<48&&k<500;k++)for(const m of Teams.generate('gen'+q.gen+'randombattle',{seed:[q.seed,q.phase,k,46]})){
const species=dex.species.get(m.species);
if(banned.has(species.num)||species.evos.some(e=>dex.species.get(e).gen<=q.gen)||m.moves.some(x=>x.startsWith('hiddenpower')))continue;
m.level=100;if(q.gen>=2&&(draw()&1))m.item="";m.ivs=specimenIVs(q.gen,draw);
if(!v.validateTeam([structuredClone(m)]))result.push(m);
}if(result.length<48)throw Error('Insufficient pool');return result.slice(0,48);}
function valid(team){const species=new Set(),items=new Set();for(const m of team){const s=m.species.toLowerCase().replace(/[^a-z0-9]/g,''),i=(m.item||'').toLowerCase().replace(/[^a-z0-9]/g,'');if(species.has(s)||(i&&items.has(i)))throw Error('Repeated species or item');species.add(s);if(i)items.add(i);}if(team.length!==3)throw Error('Three members required');}
function play(q,pilots=[choose,choose]){valid(q.team);valid(q.rival);const b=new Battle({formatid:'gen'+q.gen+'customgame',seed:q.seed,p1:{name:'p1',team:structuredClone(q.team)},p2:{name:'p2',team:structuredClone(q.rival)}});try{let n=0;while(!b.ended&&b.turn<=200&&n++<800){for(const side of b.sides){let c=pilots[side.n](side);if(c&&!side.choose(c))throw Error(side.choice.error);}if(!b.allChoicesDone())throw Error('Missing choice');b.commitChoices();}return {...(q.reportWinner?{winner:b.winner||""}:{}),win:Number(b.ended&&b.turn<=200&&b.winner==='p1'),cap:Number(!b.ended||b.turn>200)};}finally{b.destroy();}}
if(require.main===module)require('readline').createInterface({input:process.stdin}).on('line',l=>{const q=JSON.parse(l);console.log(JSON.stringify(q.pool?pool(q):q.games.map(game=>play(game))));});
module.exports={specimenIVs,random,valid,pool,play};

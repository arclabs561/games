'use strict';
const {Battle}=require(process.argv[2]);
const {pool,valid}=require('./p46');
const baseline=require('./generation_policy').choose;
const {encode,publicWeather}=require('./universal_obs');
function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296;};}
function logits(observation,model){
 const {state,actions}=observation;
 if(!Array.isArray(state)||!Array.isArray(actions)||!actions.length)throw Error('Empty observation');
 if(!model)return actions.map(()=>0);
 const {w,b,v}=model;
 if(!Array.isArray(w)||!w.length||b.length!==w.length||v.length!==w.length)throw Error('Invalid model shape');
 return actions.map(action=>{
  const input=state.concat(action.features);
  if(!input.every(Number.isFinite))throw Error('Nonfinite observation');
  let total=0;
  for(let j=0;j<w.length;j++){
   if(w[j].length!==input.length)throw Error('Model input dimension');
   let x=b[j];for(let k=0;k<input.length;k++)x+=w[j][k]*input[k];
   total+=v[j]*Math.tanh(x);
  }
  if(!Number.isFinite(total))throw Error('Nonfinite score');
  return total;
 });
}
function pick(scores,mode,draw){
 if(mode==='random')return Math.floor(draw()*scores.length);
 if(mode==='greedy')return scores.indexOf(Math.max(...scores));
 const top=Math.max(...scores),weights=scores.map(s=>Math.exp(s-top));
 let target=draw()*weights.reduce((a,b)=>a+b,0);
 for(let i=0;i<weights.length;i++){target-=weights[i];if(target<0)return i;}
 return weights.length-1;
}
function create(q){
 if(!Number.isInteger(q.gen)||q.gen<1||q.gen>4)throw Error('Supported generations 1–4');
 valid(q.team);valid(q.rival);
 const teams=q.reverse?[q.rival,q.team]:[q.team,q.rival];
 return new Battle({formatid:'gen'+q.gen+'customgame',seed:q.seed,
 p1:{name:'p1',team:structuredClone(teams[0])},p2:{name:'p2',team:structuredClone(teams[1])}});
}
function play(q,model,opponentModel=null){
 if(!['sample','greedy','baseline','random','revised'].includes(q.mode))throw Error('Unknown player mode');
 if(q.mode==='revised'&&q.gen!==3)throw Error('Revised policy requires Gen3');
 const battle=create(q),controlled=q.reverse?1:0,steps=[],draw=rng(q.randomSeed),rivalDraw=rng((q.randomSeed>>>0)^0x9e3779b9);
 try {
  let n=0;
  while(!battle.ended&&battle.turn<=200&&n++<800){
   // Obtain both decisions before submitting either command.
   const decisions=battle.sides.map((side,i)=>{
    const req=side.activeRequest;
    if(!req||req.wait)return null;
    if(i!==controlled){
     if(!opponentModel)return baseline(publicWeather(side));
     const o=encode(side);return o.actions[pick(logits(o,opponentModel),'sample',rivalDraw)].command;
    }
    if(q.mode==='baseline')return baseline(publicWeather(side));
    if(q.mode==='revised')return require('./generation_policy_v2').choose(publicWeather(side));
    const obs=encode(side);
    const scores=q.mode==='random'?obs.actions.map(()=>0):logits(obs,model);
    if(!scores.length)throw Error('No legal controlled actions');
    const chosen=pick(scores,q.mode,draw);
    if(q.mode==='sample')steps.push({state:obs.state.slice(),actions:obs.actions.map(a=>a.features.slice()),pick:chosen});
    return obs.actions[chosen].command;
   });
   for(let i=0;i<2;i++)if(decisions[i]&&!battle.sides[i].choose(decisions[i]))throw Error('Illegal action '+decisions[i]+': '+battle.sides[i].choice.error);
   if(!battle.allChoicesDone())throw Error('Missing choice');
   battle.commitChoices();
  }
  const capped=!battle.ended||battle.turn>200;
  return {outcome:capped?'C':!battle.winner?'D':battle.winner==='p'+(controlled+1)?'W':'L',steps};
 }finally{battle.destroy();}
}
function probe(q){const b=create(q);try{
 const o=encode(b.sides[0]);
 if(!o.actions.length)throw Error('No probe actions');
 const inputs=o.state.length+o.actions[0].features.length;
 if(o.actions.some(a=>o.state.length+a.features.length!==inputs))throw Error('Inconsistent action dimensions');
 return {inputs};
}finally{b.destroy();}}
if(require.main===module)require('readline').createInterface({input:process.stdin}).on('line',line=>{
 const q=JSON.parse(line);
 const result=q.pool?pool(q):q.probe?probe(q.probe):q.games.map(game=>play(game,q.model,q.opponentModel));
 console.log(JSON.stringify(result));
});
module.exports={play,probe,logits,pick};

"use strict";
const engine=require(process.argv[2]);
const {play}=require('./p46');
const choose=require('./generation_policy_v2').choose;
const oracle=require('./adaptive_oracle').createOracle(engine);
function paired(q) {
 let baselineChoice, baselineReply, search, searchedReply, shallowSearch;
 const base=play({...q,reportWinner:true},[
  side=>{const c=choose(side);if(baselineChoice!==undefined)return c;
   shallowSearch=oracle.search(side.battle,{nodeBudget:2048,maxDepth:1,samples:1,
    searchSeed:q.searchSeed,fallback:c});
   if(shallowSearch.completedDepth!==1)throw Error('Incomplete depth one');
   baselineChoice=shallowSearch.choice;return baselineChoice;},
  side=>{const c=choose(side);if(baselineReply===undefined)baselineReply=c;return c;}
 ]);
 const result=play({...q,reportWinner:true},[
  side=>{
   const c=choose(side);
   if(search)return c;
   search=oracle.search(side.battle,{nodeBudget:2048,maxDepth:2,samples:1,
    searchSeed:q.searchSeed,fallback:c});
   if(search.completedDepth!==2)throw Error('Incomplete depth two');
   return search.choice;
  },
  side=>{const c=choose(side);if(searchedReply===undefined)searchedReply=c;return c;}
 ]);
 if(baselineReply!==searchedReply)throw Error('Initial opponent decision changed');
 if(search.choice===baselineChoice && (base.winner!==result.winner||base.cap!==result.cap))
  throw Error('Unchanged opening failed to reproduce');
 return {baseline:base,oracle:result,baseline_choice:baselineChoice,
  opponent_choice:baselineReply,search,shallow_search:shallowSearch};
}
if(require.main===module)require('node:readline').createInterface({input:process.stdin})
 .on('line',line=>console.log(JSON.stringify(JSON.parse(line).games.map(paired))));
module.exports={paired};

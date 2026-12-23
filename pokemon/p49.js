"use strict";
const {pool,play}=require("./p46");
const controllers={G:require("./generation_policy").choose,T:require("./p49_policy").choose,V:require("./generation_policy_v2").choose};
function paired({gen,team,rival,seed,policy="GG"}){
  if(!/^[GTV]{2}$/.test(policy)) throw Error("Unknown policy pair");
  const pilots=Array.from(policy,k=>controllers[k]);
  return [false,true].map(reverse=>{
    const result=play({gen,team:reverse?rival:team,rival:reverse?team:rival,seed,reportWinner:true},
      reverse?[pilots[1],pilots[0]]:pilots);
    if(result.cap)return "C";
    if(!result.winner)return "D";
    return result.winner===(reverse?"p2":"p1")?"W":"L";
  });
}
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
 const q=JSON.parse(line);
 console.log(JSON.stringify(q.pool?pool(q):q.games.map(paired)));
});

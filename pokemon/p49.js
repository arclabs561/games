"use strict";
const {play}=require("./p46");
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
// Battle initialization can mutate Showdown validation caches. Keep team generation isolated.
const {Worker, isMainThread, parentPort} = require("node:worker_threads");
if (!isMainThread) {
  const {pool} = require("./p46");
  parentPort.on("message", q => parentPort.postMessage(pool(q)));
} else {
  let generator;
  const lines = require("node:readline").createInterface({input:process.stdin});
  async function serve() {
    try {
      for await (const line of lines) {
        const q=JSON.parse(line);
        if (!q.pool) {
          console.log(JSON.stringify(q.games.map(paired)));
          continue;
        }
        generator ??= new Worker(__filename,{argv:[process.argv[2]]});
        const reply=require("node:events").once(generator,"message");
        generator.postMessage(q);
        console.log(JSON.stringify((await reply)[0]));
      }
    } finally {
      if (generator) await generator.terminate();
    }
  }
  serve().catch(error => { console.error(error); process.exitCode=1; lines.close(); });
}

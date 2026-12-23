// Full-information pure-maximin prototype, derived from P19. No optimality bound.
"use strict";
const {createHash} = require("node:crypto");

function actions(side) {
  const req = side.activeRequest;
  if (!req || req.wait) return [""];
  const bench = side.pokemon.flatMap((p,i)=>!p.fainted&&!p.isActive?["switch "+(i+1)]:[]);
  if (req.forceSwitch?.some(Boolean)) return bench.length ? bench : ["pass"];
  const active = req.active[0];
  const moves = active.moves.flatMap((m,i)=>!m.disabled&&m.pp!==0?["move "+(i+1)]:[]);
  return [...moves,...(!active.trapped&&!side.active[0].trapped?bench:[])];
}
function value(b) {
  if (b.ended) return b.winner==="p1"?10:b.winner==="p2"?-10:0;
  const score = s=>s.pokemon.reduce((a,m)=>a+(m.fainted?0:1+m.hp/m.maxhp),0);
  return score(b.p1)-score(b.p2);
}
function createOracle({Battle, PRNG}) {
  // Call before either side submits choices. The live battle is read-only.
  function search(live, {nodeBudget, maxDepth=4, samples=2, searchSeed, fallback}={}) {
    if (!Number.isSafeInteger(nodeBudget)||nodeBudget<1 ||
        !Number.isInteger(maxDepth)||maxDepth<1||maxDepth>8 ||
        !Number.isInteger(samples)||samples<1||samples>16 ||
        typeof searchSeed!=="string"||!searchSeed.length)
      throw Error("Explicit positive nodeBudget and nonempty searchSeed required; depth 1–8, samples 1–16");
    if (live.gameType!=="singles" || live.sides.length!==2 || live.ended)
      throw Error("Expected an ongoing two-player singles battle");
    if (live.sides.some(s=>s.choice.actions.length)) throw Error("Search before submitting choices");
    const aa=actions(live.p1);
    if (!aa.length || !aa.includes(fallback)) throw Error("Explicit legal fallback required");
    let nodes=0, completedDepth=0, best={choice:fallback,value:null,matrix:null};
    const exhausted = Symbol("budget");
    function visit(b, depth, path) {
      if(b.ended || !depth) return {value:value(b)};
      const a=actions(b.p1), replies=actions(b.p2), state=b.toJSON();
      if (!a.length||!replies.length) throw Error("No legal actions");
      const matrix=a.map(command=>replies.map(reply=>{
        let total=0;
        for(let k=0;k<samples;k++) {
          if(nodes>=nodeBudget) throw exhausted;
          const fork=Battle.fromJSON(structuredClone(state));
          try {
            fork.calculatePP=b.calculatePP;
            // Match stream across competing actions; never consult future live RNG.
            const label=JSON.stringify([searchSeed,path,k]);
            fork.prng=new PRNG("sodium,"+createHash("sha256").update(label).digest("hex"));
            nodes++;
            if(command&&!fork.p1.choose(command)) throw Error("Illegal action "+command);
            if(reply&&!fork.p2.choose(reply)) throw Error("Illegal reply "+reply);
            if(!fork.allChoicesDone()) throw Error("Missing choices");
            fork.commitChoices();
            total+=visit(fork,depth-1,[...path,k]).value;
          } finally {fork.destroy();}
        }
        return total/samples;
      }));
      const worst=matrix.map(row=>Math.min(...row)), v=Math.max(...worst);
      return {actions:a,replies,matrix,choice:a[worst.indexOf(v)],value:v};
    }
    for(let depth=1;depth<=maxDepth;depth++) {
      try {best=visit(live,depth,[]);completedDepth=depth;}
      catch(error) {if(error!==exhausted) throw error;break;}
    }
    return {...best,nodes,nodeBudget,completedDepth,requestedDepth:maxDepth,
      fallbackUsed:completedDepth===0,
      limitation:"Full-information sampled pure maximin; heuristic leaves; no optimality bound"};
  }
  return {search};
}
module.exports={createOracle,actions};

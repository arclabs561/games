// Full-information bounded pure-maximin probe with sampled independent chance.
"use strict";
const {Battle, PRNG} = require(process.argv[2]);
const {createHash} = require("node:crypto");
const player = require("./program_player");
class Frontier extends Battle {
  calculatePP(move) { return move.pp; }
  start() {
    for (const side of this.sides)
      for (const mon of side.pokemon) mon.ppUps.fill(0);
    super.start();
  }
}
function seed(label) {
  return "sodium," + createHash("sha256").update("P19-search/" + label).digest("hex");
}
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
function probe(q) {
  if (![1,2].includes(q.depth) || !Number.isInteger(q.samples) || q.samples<1 || q.samples>4)
    throw Error("Expected depth 1–2 and 1–4 samples");
  // Match initialization events, then replace every search fork RNG independently.
  const root = new Frontier({formatid:"gen3customgame",seed:q.seed || seed("initial"),
    p1:{name:"p1",team:structuredClone(q.team)},
    p2:{name:"p2",team:structuredClone(q.rival)}});
  let nodes=0;
  function search(b,depth,path) {
    if(b.ended || !depth) return {value:value(b)};
    const aa=actions(b.p1),bb=actions(b.p2),state=b.toJSON();
    if(!aa.length||!bb.length)throw Error("No legal actions");
    const matrix=aa.map((a,i)=>bb.map((reply,j)=>{
      let total=0;
      for(let k=0;k<q.samples;k++){
        const fork=Battle.fromJSON(structuredClone(state));
        fork.calculatePP=Frontier.prototype.calculatePP;
        if (depth === q.depth && !nodes) {
          const pp = game=>game.sides.map(s=>s.pokemon.map(m=>m.moveSlots.map(v=>[v.id,v.pp,v.maxpp])));
          if (JSON.stringify(pp(fork))!==JSON.stringify(pp(b))) throw Error("PP changed during cloning");
        }
        fork.prng=new PRNG(seed(path+"/"+k));
        try{
          if(++nodes>20000)throw Error("Node budget exceeded");
          if(a&&!fork.p1.choose(a))throw Error("Illegal player choice "+a);
          if(reply&&!fork.p2.choose(reply))throw Error("Illegal reply "+reply);
          if(!fork.allChoicesDone())throw Error("Missing choices");
          fork.commitChoices();
          total+=search(fork,depth-1,path+"/"+i+"/"+j+"/"+k).value;
        } finally {fork.destroy();}
      }
      return total/q.samples;
    }));
    const worst=matrix.map(row=>Math.min(...row)),best=Math.max(...worst);
    return {actions:aa,replies:bb,matrix,choice:aa[worst.indexOf(best)],value:best};
  }
  try{
    const baseline=player.choose(root.p1,q.program||[]);
    const result=search(root,q.depth,"root");
    return {...result,baseline,nodes,depth:q.depth,samples:q.samples,
      evaluation:"terminal ±10; otherwise survivors plus summed HP fractions",
      limitation:"Pure maximin, sampled chance, bounded request depth. No optimality bound."};
  } finally {root.destroy();}
}
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  console.log(JSON.stringify(probe(JSON.parse(line))));
});

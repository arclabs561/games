"use strict";
const {Battle,Dex,TeamValidator}=require(process.argv[2]);
const generation=Number(process.argv[3]), initial=Number(process.argv[4]);
if(!Number.isInteger(generation)||generation<1||generation>9||!Number.isInteger(initial)||initial<0||initial>0xffffffff)throw Error("Invalid generation or seed");
let state=initial;
const draw=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
const dex=Dex.mod("gen"+generation);
const templates=[
["Pikachu",["Thunderbolt","Quick Attack","Thunder Wave","Agility"],"Static"],
["Eevee",["Quick Attack","Tail Whip","Sand Attack","Swift"],"Run Away"],
["Gyarados",["Bite","Leer","Hydro Pump","Hyper Beam"],"Intimidate"],
];
const team=()=>templates.map(([species,moves,ability])=>({
species,moves:[...moves],level:100,ability:generation>=3?ability:"",nature:"Hardy",item:"",
ivs:Object.fromEntries(["hp","atk","def","spa","spd","spe"].map(k=>[k,2*Math.floor(draw()*16)])),
evs:{hp:0,atk:0,def:0,spa:0,spd:0,spe:0}
}));
const options=process.argv[5]?JSON.parse(process.argv[5]):null;
const teams=[team(),team()];
if(options){
 if(!Number.isInteger(options.round)||options.round<0||options.round>9)throw Error("Invalid round");
 teams[0]=structuredClone(options.team);
 const floor=Math.min(28,options.round*3);
 for(const mon of teams[1]){
  for(const key of Object.keys(mon.ivs))mon.ivs[key]=2*Math.floor((floor+Math.floor(draw()*(31-floor)))/2);
 }
 // A seeded Fisher-Yates shuffle changes the opponent lead without changing legality.
 for(let i=2;i>0;i--){const j=Math.floor(draw()*(i+1));[teams[1][i],teams[1][j]]=[teams[1][j],teams[1][i]]}
}
if(generation<=2)for(const t of teams)for(const p of t){
 p.ivs.spd=p.ivs.spa;
 p.ivs.hp=2*((((p.ivs.atk/2)&1)<<3)|(((p.ivs.def/2)&1)<<2)|(((p.ivs.spe/2)&1)<<1)|((p.ivs.spa/2)&1));
}
const validator=new TeamValidator({...Dex.formats.get("gen"+generation+"customgame"),name:"Generation demonstration",ruleset:["Obtainable","Max Team Size = 3"]});
for(const t of teams){const errors=validator.validateTeam(t);if(errors)throw Error(errors.join("\n"))}
const seed=Array.from({length:4},()=>Math.floor(draw()*65536));
const b=new Battle({formatid:"gen"+generation+"customgame",seed,p1:{name:"p1",team:structuredClone(teams[0])},p2:{name:"p2",team:structuredClone(teams[1])}});
const commands=[];
function choose(side){
 const req=side.activeRequest;
 if(!req||req.wait)return null;
 if(req.teamPreview)return "team 123";
 if(req.forceSwitch){const i=side.pokemon.findIndex(p=>!p.fainted&&!p.isActive);return "switch "+(i+1)}
 const legal=req.active[0].moves.map((m,i)=>({m,i})).filter(x=>!x.m.disabled&&x.m.pp>0);
 if(!legal.length)return "move 1";
 const foe=side.foe.active[0];
 const score=x=>{const m=dex.moves.get(x.m.id);return m.category==="Status"?0:(dex.getImmunity(m,foe.species)?1:0)*m.basePower*2**dex.getEffectiveness(m,foe.species)*(m.accuracy===true?1:m.accuracy/100)};
 legal.sort((a,z)=>score(z)-score(a)||a.i-z.i);
 return "move "+(legal[0].i+1);
}
try{
 while(!b.ended&&b.turn<=200){
  const choices=b.sides.map(choose);
  for(let i=0;i<2;i++)if(choices[i]&&!b.sides[i].choose(choices[i]))throw Error(b.sides[i].choice.error);
  if(!b.allChoicesDone())throw Error("Incomplete turn");
  commands.push(choices);b.commitChoices();
 }
 console.log(JSON.stringify({generation,seed:initial,teams,winner:b.winner,turn:b.turn,capped:!b.ended||b.turn>200,commands,log:b.log.filter(x=>!x.startsWith("|t:")),limits:["Hypothetical three-on-three singles, one match","Same three species in both parties; randomized imperfect IVs, zero EVs, neutral nature, no held items","Generation-specific Showdown obtainability, without a cartridge acquisition witness","Greedy power/type/accuracy policy; no voluntary switching or generational transformation actions","Showdown PP defaults; no facility progression, rental, or cartridge trainer AI"]}));
}finally{b.destroy()}

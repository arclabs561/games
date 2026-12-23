"use strict";
const {Dex,TeamValidator}=require(process.argv[2]);
const dex=Dex.mod("gen3");
const validator=new TeamValidator({...Dex.formats.get("gen3customgame"),name:"P18 transferable",ruleset:["Obtainable","Species Clause"]});
const input=require("node:readline").createInterface({input:process.stdin});
input.on("line",line=>{
 const q=JSON.parse(line);
 if(q.names) console.log(JSON.stringify(Object.fromEntries(q.names.map(n=>{const s=dex.species.get(n);return[n,{base:s.baseStats,abilities:Object.values(s.abilities)}]}))));
 else console.log(JSON.stringify(q.teams.map(team=>{
  if(team.length!==3||team.some(m=>m.level!==q.level||Object.values(m.ivs||{}).every(v=>v===31)))return false;
  const names=team.map(m=>dex.species.get(m.species).name);
  const banned=new Set(["Mew","Mewtwo","Ho-Oh","Lugia","Celebi","Kyogre","Groudon","Rayquaza","Jirachi","Deoxys"]);
  const items=team.map(m=>dex.items.get(m.item||"").id).filter(Boolean);
  if(new Set(names).size!==3||names.some(n=>banned.has(n))||new Set(items).size!==items.length)return false;
  const cleaned=team.map(m=>Object.fromEntries(Object.entries(m).filter(([k])=>!k.startsWith("_"))));
  return !validator.validateTeam(structuredClone(cleaned));
 })));
});

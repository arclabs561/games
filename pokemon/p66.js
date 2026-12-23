"use strict";
const {play}=require("./p46");
const {controller}=require("./p64");
const policies={
 guided:{mode:"guided",genes:require("./results/p61.json").rows[0].winners.guided},
 neural:{mode:"neural",model:require("./results/p58-player.json")},
 revised:{mode:"v2"}
};
function run({team,rivals,seeds}) {
 const result={};
 for(const [name,spec] of Object.entries(policies)){
  let outcomes="";
  for(const [j,rival] of rivals.entries())for(const reverse of [false,true]){
   const us=controller(spec).choose,them=controller(policies.revised).choose;
   const game=play({team:reverse?rival:team,rival:reverse?team:rival,gen:3,seed:seeds[j],reportWinner:true},
     reverse?[them,us]:[us,them]);
   outcomes+=game.cap?"C":!game.winner?"D":game.winner===(reverse?"p2":"p1")?"W":"L";
  }
  result[name]=outcomes;
 }
 return result;
}
require("node:readline").createInterface({input:process.stdin}).on("line",line=>console.log(JSON.stringify(run(JSON.parse(line)))));

// Check NPC data separately from what a human player can obtain.
"use strict";
const fs = require("node:fs");
const {Dex, TeamValidator} = require(process.argv[2]);
const dex = Dex.mod("gen3");
const validator = new TeamValidator({
  ...Dex.formats.get("gen3customgame"),
  name:"Gen III transferable",
  ruleset:["Obtainable"],
});
const entries=JSON.parse(fs.readFileSync(0,"utf8"));
const flags={};
for (const [key,mon] of Object.entries(entries)) {
  if (!dex.species.get(mon.species).exists ||
      !dex.abilities.get(mon.ability).exists ||
      !dex.natures.get(mon.nature).exists ||
      (mon.item && !dex.items.get(mon.item).exists) ||
      mon.moves.some(m=>!dex.moves.get(m).exists))
    throw Error("Invalid Frontier template "+key+" "+JSON.stringify(mon));
  const errors=validator.validateTeam([structuredClone(mon)]);
  if (errors) flags[key]=errors;
}
console.log(JSON.stringify(flags));

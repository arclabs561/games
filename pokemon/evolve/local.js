"use strict";
// Lets an evolved program enter a tournament, where it can meet players from outside: with `think` it looks ahead.
const {load, player} = require("./view"), {ahead} = require("./ahead");
const OLD = {plan: "../plan_player", estimate: "../generation_policy", gen3: "../tactical_retaliation"};
// `library` names the players it takes the opponent for, and "" is the program itself, as in `worker.js`.
function seats(file, names) {
  return names.map(name => {
    if (OLD[name]) return () => require(OLD[name]).choose;
    const fresh = load(name || file);
    return () => player(fresh);
  });
}
module.exports = (file, think) => ({create({seed}) {
  if (!think) return player(load(file));
  // The tournament worker's first argument is the simulator.
  return ahead(require(process.argv[2]).Battle, load(file), {...think, library: seats(file, think.library || [""]), seed});
}});

"use strict";
// Lets an evolved program enter a tournament, where it can meet players from outside: with `think` it looks ahead.
const {load, player} = require("./view"), {ahead} = require("./ahead");
module.exports = (file, think) => ({create({seed}) {
  if (!think) return player(load(file));
  // The tournament worker's first argument is the simulator.
  return ahead(require(process.argv[2]).Battle, load(file), {...think, seed});
}});

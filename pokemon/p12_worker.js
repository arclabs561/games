"use strict";
// Process-local adapter for the historical Damage controller. Tower opponents
// start at base PP. The player's preparation budget also includes zero PP Ups.
const { Battle } = require(process.argv[2]);
const start = Battle.prototype.start;
Battle.prototype.calculatePP = (move) => move.pp;
Battle.prototype.start = function () {
  for (const s of this.sides)
    for (const p of s.pokemon) {
      p.ppUps.fill(0);
      for (const m of p.moveSlots)
        if (m.maxpp !== this.dex.moves.get(m.id).pp)
          throw Error("Unexpected boosted PP");
    }
  return start.call(this);
};
require("./dome.js");

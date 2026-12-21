"use strict";
const assert = require("node:assert/strict");
const { Battle } = require(process.argv[2]);
const { suggest, damage } = require("../pokemon/dome_policy");
const set = (species, moves) => ({
  species,
  moves,
  level: 50,
  nature: "Hardy",
  ability: species === "Gardevoir" ? "Synchronize" : "White Smoke",
  ivs: { hp: 16, atk: 16, def: 16, spa: 16, spd: 16, spe: 16 },
  evs: { hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84 },
});
const b = new Battle({
  formatid: "gen3customgame",
  seed: [1, 2, 3, 4],
  p1: { name: "p1", team: [set("Gardevoir", ["Psychic", "Calm Mind"])] },
  p2: { name: "p2", team: [set("Torkoal", ["Flamethrower", "Body Slam"])] },
});
const [a, d] = b.sides.map((s) => s.active[0]);
const move = b.dex.moves.get("bodyslam");
const normal = damage(b, d, a, move);
d.status = "brn";
assert.equal(damage(b, d, a, move), normal / 2);
d.status = "";
const flame = b.dex.moves.get("flamethrower");
const dry = damage(b, d, a, flame);
b.field.weather = "raindance";
assert.equal(damage(b, d, a, flame), dry / 2);
b.field.weather = "";
const answer = suggest(b.sides[0]);
assert.ok(b.sides[0].choose(answer.choice));
assert.ok(answer.reason.length > 10);
// Hidden IVs and EVs never enter the recommendation.
const old = suggest(b.sides[0]);
d.set.ivs.spd = 31;
d.set.evs.spd = 252;
d.storedStats.spd = 999;
assert.deepEqual(suggest(b.sides[0]), old);
b.destroy();
console.log(
  "Damage accounts for burn/weather; suggestion legal; hidden defense ignored.",
);

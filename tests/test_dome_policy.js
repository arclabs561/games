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
const { speedOf, residual } = require("../pokemon/dome_policy");
function scene(left, right) {
  return new Battle({
    formatid: "gen3customgame",
    seed: [1, 2, 3, 4],
    p1: { name: "p1", team: [left] },
    p2: { name: "p2", team: [right] },
  });
}
const w = scene(
  { ...set("Ludicolo", ["Rain Dance", "Surf"]), ability: "Swift Swim" },
  set("Blissey", ["Ember"]),
);
const swimmer = w.sides[0].active[0];
assert.equal(
  speedOf(swimmer, true, "raindance"),
  2 * speedOf(swimmer, true, ""),
);
assert.equal(suggest(w.sides[0]).choice, "move 1");
w.field.weather = "raindance";
assert.equal(speedOf(swimmer, true, "raindance"), swimmer.getStat("spe"));
assert.equal(suggest(w.sides[0]).choice, "move 2");
assert.equal(residual(swimmer, "sandstorm"), Math.floor(swimmer.maxhp / 16));
w.destroy();
const c = scene(
  set("Gardevoir", ["Psychic", "Calm Mind"]),
  set("Torkoal", ["Flamethrower"]),
);
c.sides[1].active[0].hp = 1;
assert.equal(suggest(c.sides[0]).choice, "move 1");
assert.ok(c.sides[0].choose(suggest(c.sides[0]).choice));
c.destroy();
const h = scene(
  { ...set("Hariyama", ["Vital Throw"]), ability: "Thick Fat" },
  set("Torkoal", ["Flamethrower"]),
);
const tank = h.sides[0].active[0],
  fire = h.sides[1].active[0];
const reduced = damage(h, fire, tank, h.dex.moves.get("flamethrower"), false);
tank.ability = "guts";
assert.equal(
  damage(h, fire, tank, h.dex.moves.get("flamethrower"), false),
  2 * reduced,
);
h.destroy();
const r = scene(
  { ...set("Starmie", ["Recover", "Water Gun"]), ability: "Natural Cure" },
  set("Blissey", ["Ember"]),
);
r.sides[0].active[0].hp = Math.floor(r.sides[0].active[0].maxhp / 2);
assert.equal(suggest(r.sides[0]).choice, "move 1");
r.destroy();
console.log(
  "Weather setup, Swift Swim, residual damage, recovery, Thick Fat and setup KO regression pass.",
);
const magnet = { ...set("Magneton", ["Thunderbolt"]), ability: "Magnet Pull" };
const trapped = new Battle({
  formatid: "gen3customgame",
  seed: [1, 2, 3, 4],
  p1: {
    name: "p1",
    team: [
      structuredClone(magnet),
      { ...set("Flygon", ["Earthquake"]), ability: "Levitate" },
    ],
  },
  p2: { name: "p2", team: [structuredClone(magnet)] },
});
trapped.p1.active[0].hp = 1;
assert.ok(trapped.p1.activeRequest.active[0].maybeTrapped);
const safe = suggest(trapped.p1).choice;
assert.equal(safe, "move 1");
assert.ok(trapped.p1.choose(safe));
trapped.destroy();

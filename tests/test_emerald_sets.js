"use strict";
const assert = require("node:assert/strict");
const { build, suitable } = require("../pokemon/emerald_sets");
const { Dex } = require(process.argv[2]);
const dex = Dex.mod("gen3");
const specimen = (species) => ({
  species,
  level: 50,
  ivs: { hp: 16, atk: 16, def: 16, spa: 16, spd: 16, spe: 16 },
  evs: { hp: 85, atk: 84, def: 84, spa: 84, spd: 84, spe: 84 },
  nature: "Hardy",
  item: "",
});
const names = [
  "Gyarados",
  "Flygon",
  "Magikarp",
  "Ditto",
  "Wynaut",
  "Wobbuffet",
  "Abra",
  "Cascoon",
  "Silcoon",
  "Smeargle",
  "Latios",
  "Pelipper",
];
const { sets, excluded } = build(
  process.argv[2],
  process.argv[3],
  Object.fromEntries(names.map((n) => [n, specimen(n)])),
);
assert.ok(sets.Pelipper.moves.includes("Surf"));
assert.ok(!sets.Gyarados.moves.includes("Ice Beam"));
assert.ok(!sets.Flygon.moves.includes("Earthquake"));
assert.ok(sets.Latios, "Tier bans must not reject an obtainable species");
assert.deepEqual(excluded, {});
assert.deepEqual(sets.Ditto.moves, ["Transform"]);
assert.deepEqual(sets.Abra.moves, ["Psychic"]);
assert.ok(sets.Smeargle.moves.includes("Spore"));
assert.ok(sets.Cascoon.moves.includes("Tackle"));
assert.ok(sets.Wynaut.moves.includes("Mirror Coat"));
assert.ok(sets.Magikarp.moves.includes("Tackle"));
for (const m of [
  "Fly",
  "Dive",
  "Outrage",
  "Hyper Beam",
  "Self-Destruct",
  "Counter",
  "Focus Punch",
  "Solar Beam",
])
  assert.equal(suitable(dex.moves.get(m)), false, m);
for (const s of [sets.Pelipper, sets.Magikarp, sets.Latios])
  for (const m of s.moves) assert.ok(suitable(dex.moves.get(m)));
console.log(
  "Emerald source selection, HM coverage, tier independence and exclusions pass.",
);

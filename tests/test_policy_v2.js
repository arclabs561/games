"use strict";
const assert = require("node:assert/strict");
const dex = require(process.argv[2]).Dex.mod("gen3");
const p = require("../pokemon/policy_v2");
const mon = (name, ability = "") => ({
  species: dex.species.get(name),
  ability,
  status: "",
  hp: 100,
  maxhp: 100,
});
for (const name of ["Solrock", "Claydol", "Flygon"])
  assert.ok(p.moveImmune(dex, dex.moves.get("earthquake"), mon(name)), name);
for (const name of ["Banette", "Shuppet", "Vigoroth"])
  assert.equal(
    p.canInflictStatus(dex, dex.moves.get("spore"), mon(name)),
    false,
    name,
  );
assert.equal(
  p.canInflictStatus(dex, dex.moves.get("spore"), mon("Camerupt")),
  true,
);
const swellow = mon("Swellow");
swellow.status = "brn";
assert.equal(
  p.burnMultiplier(swellow) * p.inferredAttackMultiplier(swellow),
  1.5,
);
const camerupt = mon("Camerupt");
camerupt.status = "brn";
assert.equal(p.burnMultiplier(camerupt), 0.5);
// Unknown alternate abilities must never be obtained from the engine object.
const lanturn = mon("Lanturn", "voltabsorb");
assert.equal(p.knownAbility(lanturn), "");
assert.equal(p.moveImmune(dex, dex.moves.get("thunderbolt"), lanturn), false);
assert.equal(
  p.moveImmune(dex, dex.moves.get("thunderbolt"), lanturn, true),
  true,
);
assert.equal(p.visibleHPFraction({ hp: 101, maxhp: 200 }), 0.51);
assert.equal(p.visibleHPFraction({ hp: 102, maxhp: 200 }), 0.51);
const shedinja = mon("Shedinja");
assert.ok(p.moveImmune(dex, dex.moves.get("surf"), shedinja));
assert.equal(p.moveImmune(dex, dex.moves.get("flamethrower"), shedinja), false);
console.log(
  "Observable immunity, sleep, Guts, hidden ability and HP precision tests pass.",
);

assert.equal(
  p.canInflictStatus(dex, dex.moves.get("spore"), mon("Dusclops")),
  true,
);

// Direct policy calls use synthetic observations, without advancing a battle.
const policy = require("../pokemon/dome_policy");
function observed(name, hp = 200, defense = 100) {
  return {
    ...mon(name),
    level: 50,
    hp,
    maxhp: hp,
    boosts: {},
    isActive: true,
    fainted: false,
    getStat: (stat) => (["def", "spd"].includes(stat) ? defense : 100),
  };
}
const field = { dex, field: { weather: "" }, turn: 1 };
const attacker = observed("Camerupt"),
  levitator = observed("Solrock");
const earthquake = dex.moves.get("earthquake");
policy.configurePolicy({ p10: false });
const legacy = policy.damage(field, attacker, levitator, earthquake);
assert.ok(legacy > 0);
policy.configurePolicy({ p10: true });
assert.equal(policy.damage(field, attacker, levitator, earthquake), 0);
const guts = observed("Swellow");
guts.status = "brn";
const target = observed("Camerupt");
const aerial = dex.moves.get("aerialace");
const corrected = policy.damage(field, guts, target, aerial, false);
policy.configurePolicy({ p10: false });
assert.equal(policy.damage(field, guts, target, aerial, false) * 2, corrected);
assert.equal(policy.damage(field, attacker, levitator, earthquake), legacy);
policy.configurePolicy({ p10: true });
const me = observed("Camerupt"),
  foe = observed("Gyarados", 500),
  bench = observed("Camerupt", 1000, 1000);
bench.isActive = false;
foe.lastMove = dex.moves.get("surf");
const risk = policy.damage(field, foe, me, foe.lastMove, false);
me.hp = risk / 0.9;
function side() {
  return {
    battle: field,
    active: [me],
    foe: { active: [foe] },
    pokemon: [me, bench],
    activeRequest: { active: [{ moves: [{ id: "strength", pp: 10 }] }] },
  };
}
assert.equal(policy.tactical(side(), "tactical-safe"), "switch 2");
assert.equal(policy.tactical(side(), "tactical-bold"), "move 1");
assert.equal(policy.tactical(side(), "tactical"), "move 1");
policy.configurePolicy({ p10: false });
// Exercise both CLI modes through an empty catalog registration, with no games.
const { spawnSync } = require("node:child_process");
const path = require("node:path");
for (const flag of [[], ["--p10"]]) {
  const child = spawnSync(
    process.execPath,
    [path.join(__dirname, "../pokemon/dome.js"), process.argv[2], ...flag],
    { input: '{"expanded":{}}\n', encoding: "utf8" },
  );
  assert.equal(child.status, 0, child.stderr);
  assert.equal(child.stdout.trim(), "0");
}
console.log(
  "P10 opt-in, legacy preservation, tactical variants and both CLI modes pass.",
);
assert.equal(
  p.moveImmune(dex, dex.moves.get("thunderwave"), mon("Jolteon")),
  false,
);
assert.equal(
  p.moveImmune(dex, dex.moves.get("thunderbolt"), mon("Jolteon")),
  true,
);
assert.equal(
  p.moveImmune(dex, dex.moves.get("flamethrower"), {
    ...mon("Ninetales"),
    status: "frz",
  }),
  false,
);

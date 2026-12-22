"use strict";
// Deterministic functional fixtures. These check selected mechanics, not ROM equivalence.
const assert = require("node:assert/strict");
const { Battle } = require(process.argv[2]);
const results = [];
function mon(species, moves, ability, item = "") {
  return {
    species,
    moves,
    ability,
    item,
    level: 50,
    nature: "Hardy",
    ivs: { hp: 17, atk: 17, def: 17, spa: 17, spd: 17, spe: 17 },
    evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
  };
}
function check(name, left, right, test) {
  const b = new Battle({
    formatid: "gen3customgame",
    seed: [1, 2, 3, 4],
    p1: { name: "p1", team: [left] },
    p2: { name: "p2", team: [right] },
  });
  try {
    test(b, b.p1.active[0], b.p2.active[0]);
    results.push(name);
  } finally {
    b.destroy();
  }
}
function turn(b, a = 1, c = 1) {
  b.makeChoices("move " + a, "move " + c);
}
const idle = () => mon("Blissey", ["Splash"], "Natural Cure");
for (const weather of ["Sandstorm", "Hail"])
  check(
    weather + " damages Shedinja",
    mon("Shedinja", ["Splash"], "Wonder Guard"),
    mon("Blissey", [weather], "Natural Cure"),
    (b, a) => {
      turn(b);
      assert.equal(a.hp, 0);
    },
  );
check(
  "Wonder Guard blocks neutral damage",
  mon("Shedinja", ["Splash"], "Wonder Guard"),
  mon("Blissey", ["Tackle"], "Natural Cure"),
  (b, a) => {
    turn(b);
    assert.equal(a.hp, 1);
  },
);
check(
  "Struggle bypasses Wonder Guard",
  mon("Shedinja", ["Splash"], "Wonder Guard"),
  mon("Blissey", ["Splash"], "Natural Cure"),
  (b, a, c) => {
    c.moveSlots[0].pp = 0;
    b.makeRequest("move");
    turn(b);
    assert.equal(a.hp, 0);
  },
);
check(
  "Thunder Wave bypasses Volt Absorb in Gen III",
  mon("Jolteon", ["Thunder Wave"], "Volt Absorb"),
  mon("Lanturn", ["Splash"], "Volt Absorb"),
  (b, a, c) => {
    turn(b);
    assert.equal(c.status, "par");
  },
);
check(
  "Volt Absorb stops damaging Electric moves",
  mon("Jolteon", ["Thunderbolt"], "Volt Absorb"),
  mon("Lanturn", ["Splash"], "Volt Absorb"),
  (b, a, c) => {
    turn(b);
    assert.equal(c.hp, c.maxhp);
  },
);
check(
  "Flash Fire is disabled while frozen",
  mon("Ninetales", ["Splash"], "Flash Fire"),
  mon("Blissey", ["Ember"], "Natural Cure"),
  (b, a) => {
    a.setStatus("frz");
    turn(b);
    assert.ok(a.hp < a.maxhp);
    assert.equal(a.status, "");
  },
);
check(
  "Counter returns twice physical damage",
  mon("Blissey", ["Tackle"], "Natural Cure"),
  mon("Wobbuffet", ["Counter"], "Shadow Tag"),
  (b, a, c) => {
    turn(b);
    assert.equal(a.maxhp - a.hp, 2 * (c.maxhp - c.hp));
    assert.ok(c.hp < c.maxhp);
  },
);
check(
  "Mirror Coat returns twice special damage",
  mon("Blissey", ["Water Gun"], "Natural Cure"),
  mon("Wobbuffet", ["Mirror Coat"], "Shadow Tag"),
  (b, a, c) => {
    turn(b);
    assert.equal(a.maxhp - a.hp, 2 * (c.maxhp - c.hp));
    assert.ok(c.hp < c.maxhp);
  },
);
check("Gen III categories are type-based", idle(), idle(), (b) => {
  assert.equal(b.dex.moves.get("shadowball").category, "Physical");
  assert.equal(b.dex.moves.get("bite").category, "Special");
  assert.equal(b.dex.moves.get("dragonclaw").category, "Special");
});
check("Paralysis quarters Speed", idle(), idle(), (b, a) => {
  const speed = a.getStat("spe");
  a.setStatus("par");
  assert.equal(a.getStat("spe"), Math.floor(speed / 4));
});
check(
  "Burn halves physical damage and removes one eighth HP",
  mon("Blissey", ["Tackle"], "Natural Cure"),
  idle(),
  (b, a, c) => {
    const m = { ...b.dex.getActiveMove("tackle"), crit: false };
    const rng = b.prng.getSeed();
    const normal = b.actions.getDamage(a, c, m);
    a.setStatus("brn");
    b.prng.setSeed(rng);
    const burned = b.actions.getDamage(a, c, { ...m });
    assert.ok(Math.abs(normal / 2 - burned) <= 1);
    a.moveSlots[0].id = "splash";
    a.moveSlots[0].move = "Splash";
    b.makeRequest("move");
    turn(b);
    assert.equal(a.maxhp - a.hp, Math.floor(a.maxhp / 8));
  },
);
check(
  "Choice Band boosts Attack and locks the first move",
  mon("Metagross", ["Tackle", "Splash"], "Clear Body", "Choice Band"),
  idle(),
  (b, a) => {
    const plain = a.storedStats.atk;
    assert.equal(a.getStat("atk"), Math.floor(plain * 1.5));
    turn(b);
    assert.equal(b.p1.activeRequest.active[0].moves[1].disabled, true);
  },
);
check(
  "Sitrus Berry restores 30 HP in Gen III",
  mon("Blissey", ["Splash"], "Natural Cure", "Sitrus Berry"),
  idle(),
  (b, a) => {
    a.hp = Math.floor(a.maxhp / 2) - 40;
    const before = a.hp;
    turn(b);
    assert.equal(a.hp - before, 30);
    assert.equal(a.item, "");
  },
);
console.log(JSON.stringify({ checks: results, passed: results.length }));

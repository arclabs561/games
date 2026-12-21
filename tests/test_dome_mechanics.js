"use strict";
// Engine regression fixtures, independent of optimization scores.
// Run with node tests/test_dome_mechanics.js /path/to/showdown/dist/sim.
const assert = require("node:assert/strict");
const { Battle } = require(process.argv[2]);
const stats = { hp: 16, atk: 16, def: 16, spa: 16, spd: 16, spe: 16 };
function mon(species, moves, ability) {
  return {
    species,
    moves,
    ability,
    level: 50,
    nature: "Hardy",
    ivs: stats,
    evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
  };
}
function battle(a, b) {
  return new Battle({
    formatid: "gen3customgame",
    seed: [1, 2, 3, 4],
    p1: { name: "p1", team: a },
    p2: { name: "p2", team: b },
  });
}
function turn(b, a = "move 1", c = "move 1") {
  const before = b.turn;
  b.makeChoices(a, c);
  assert.equal(b.turn, before + 1);
  assert(!b.log.some((l) => l.startsWith("|error|")));
}
const measured = {};
// Equal seed and action count isolate each weather's damage modifier.
function waterDamage(weather) {
  const b = battle(
    [mon("Blastoise", ["Water Gun", "Splash"], "Torrent")],
    [mon("Snorlax", [weather || "Splash", "Splash"], "Immunity")],
  );
  turn(b, "move 2");
  const target = b.p2.active[0],
    before = target.hp;
  turn(b, "move 1", "move 2");
  const loss = before - target.hp;
  if (weather) {
    assert.equal(
      b.field.weather,
      weather === "Rain Dance" ? "raindance" : "sunnyday",
    );
    turn(b, "move 2", "move 2");
    turn(b, "move 2", "move 2");
    assert(b.field.weather);
    turn(b, "move 2", "move 2");
    assert.equal(b.field.weather, "");
  }
  b.destroy();
  return loss;
}
measured.water = {
  clear: waterDamage(),
  rain: waterDamage("Rain Dance"),
  sun: waterDamage("Sunny Day"),
};
assert(measured.water.rain > measured.water.clear);
assert(measured.water.sun < measured.water.clear);
for (const [weather, species, ability] of [
  ["Sandstorm", "Flygon", "Levitate"],
  ["Hail", "Walrein", "Thick Fat"],
]) {
  const b = battle(
    [mon(species, [weather], ability)],
    [mon("Snorlax", ["Splash"], "Immunity")],
  );
  const p = b.p1.active[0],
    q = b.p2.active[0],
    hp = q.hp;
  turn(b);
  assert.equal(p.hp, p.maxhp);
  assert.equal(hp - q.hp, Math.floor(q.maxhp / 16));
  measured[weather] = hp - q.hp;
  b.destroy();
}
for (const [target, ability, move] of [
  ["Flygon", "Levitate", "Earthquake"],
  ["Gyarados", "Intimidate", "Earthquake"],
  ["Lanturn", "Volt Absorb", "Thunderbolt"],
]) {
  const b = battle(
    [mon("Snorlax", [move], "Immunity")],
    [mon(target, ["Splash"], ability)],
  );
  turn(b);
  assert.equal(b.p2.active[0].hp, b.p2.active[0].maxhp);
  assert(
    b.log.some(
      (l) =>
        l.includes("|-immune|") || l.includes("[from] ability: Volt Absorb"),
    ),
  );
  b.destroy();
}
for (const [species, ability, weather] of [
  ["Kingdra", "Swift Swim", "Rain Dance"],
  ["Vileplume", "Chlorophyll", "Sunny Day"],
]) {
  const b = battle(
    [mon(species, ["Splash"], ability)],
    [mon("Snorlax", [weather], "Immunity")],
  );
  const p = b.p1.active[0],
    speed = p.getStat("spe");
  turn(b);
  assert.equal(p.getStat("spe"), 2 * speed);
  measured[ability] = [speed, p.getStat("spe")];
  b.destroy();
}
function screenDamage(screen, attack) {
  const b = battle(
    [mon("Snorlax", [attack, "Splash"], "Immunity")],
    [mon("Blastoise", [screen || "Splash", "Splash"], "Torrent")],
  );
  turn(b, "move 2");
  const hp = b.p2.active[0].hp;
  turn(b, "move 1", "move 2");
  const loss = hp - b.p2.active[0].hp;
  b.destroy();
  return loss;
}
for (const [screen, attack] of [
  ["Reflect", "Tackle"],
  ["Light Screen", "Water Gun"],
]) {
  const clear = screenDamage(null, attack),
    reduced = screenDamage(screen, attack);
  assert(reduced > 0 && reduced < clear);
  measured[screen] = [clear, reduced];
}
{
  const b = battle(
    [mon("Skarmory", ["Spikes"], "Keen Eye")],
    [
      mon("Blastoise", ["Splash"], "Torrent"),
      mon("Snorlax", ["Splash"], "Immunity"),
      mon("Gyarados", ["Splash"], "Intimidate"),
    ],
  );
  turn(b);
  const q = b.p2.pokemon[1];
  turn(b, "move 1", "switch 2");
  assert.equal(q.maxhp - q.hp, Math.floor(q.maxhp / 8));
  measured.spikes = q.maxhp - q.hp;
  turn(b, "move 1", "switch 3");
  assert.equal(b.p2.active[0].hp, b.p2.active[0].maxhp);
  b.destroy();
}
{
  const target = mon("Snorlax", ["Splash"], "Immunity");
  target.evs.spe = 8; // Speed 44 makes the quarter-speed assertion exact.
  const b = battle([mon("Raichu", ["Thunder Wave"], "Static")], [target]);
  const q = b.p2.active[0],
    speed = q.getStat("spe");
  turn(b);
  assert.equal(q.status, "par");
  assert.equal(q.getStat("spe"), Math.floor(speed / 4));
  measured.paralysis = [speed, q.getStat("spe")];
  b.destroy();
}
// Pin the mismatch separately. Emerald battle_main.c uses integer division.
{
  const b = battle(
    [mon("Raichu", ["Thunder Wave"], "Static")],
    [mon("Snorlax", ["Splash"], "Immunity")],
  );
  const q = b.p2.active[0];
  assert.equal(q.getStat("spe"), 43);
  turn(b);
  measured.paralysisEdge = {
    showdown: q.getStat("spe"),
    emerald: Math.floor(43 / 4),
  };
  assert.deepEqual(measured.paralysisEdge, { showdown: 11, emerald: 10 });
  b.destroy();
}
console.log(JSON.stringify(measured));

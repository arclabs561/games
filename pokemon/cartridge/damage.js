"use strict";
// Draws random attacks and prints each one with Showdown's damage. Usage: node damage.js SIM COUNT SEED
const {Battle, Dex} = require(process.argv[2]);
const [count, seed] = process.argv.slice(3).map(Number);
const dex = Dex.mod("gen3");
let state = seed >>> 0;
const random = n => {  // mulberry32
  state = (state + 0x6d2b79f5) >>> 0;
  let t = Math.imul(state ^ (state >>> 15), 1 | state);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return Math.floor(((t ^ (t >>> 14)) >>> 0) / 4294967296 * n);
};
const pick = list => list[random(list.length)];
const known = x => x.exists && x.gen <= 3 && !x.isNonstandard;
const skip = new Set(process.argv[5] ? process.argv[5].split(",") : []);
// Moves whose power or type depends on more than this test sets are left out.
const moves = dex.moves.all().filter(m => known(m) && m.category !== "Status" && m.basePower > 1 && !m.basePowerCallback
  && !m.damageCallback && !m.damage && !m.ohko && !m.onModifyMove && !m.onModifyType && (!m.onBasePower || m.id === "solarbeam")
  && !m.ignoreImmunity && !["struggle", "hiddenpower"].includes(m.id) && !skip.has("MOVE_" + m.id));
// Shedinja's ability acts outside this step, and Castform changes with the weather.
const species = dex.species.all().filter(s => known(s) && !s.forme && !["shedinja", "castform"].includes(s.id) && !skip.has("SPECIES_" + s.id));
const items = dex.items.all().filter(i => known(i) && !i.isBerry && !skip.has("ITEM_" + i.id));
const weathers = ["", "raindance", "sunnyday", "sandstorm", "hail"];
const stats = ["atk", "def", "spa", "spd"];
const mon = () => {
  const s = pick(species), level = pick([50, 100, 1 + random(100)]);
  const some = f => Object.fromEntries(["hp", ...stats, "spe"].map(k => [k, f()]));
  return {species: s.name, level, ability: pick(Object.entries(s.abilities).filter(([k]) => k !== "H").map(x => x[1])),
    item: random(2) ? pick(items).name : "", nature: pick(dex.natures.all()).name, moves: ["tackle"],
    ivs: some(() => random(32)), evs: some(() => pick([0, 252]))};
};
for (let n = 0; n < count; n++) {
  const b = new Battle({formatid: "gen3customgame", seed: [1, 2, 3, 4], p1: {team: [mon()]}, p2: {team: [mon()]}});
  const [a, d] = [b.p1.active[0], b.p2.active[0]];
  const move = dex.getActiveMove(pick(moves).id), status = [0, 0], boosts = [];
  const w = random(3) ? 0 : 1 + random(4), roll = random(16);
  b.field.weather = weathers[w];
  [a, d].forEach((m, i) => {
    m.hp = 1 + random(m.maxhp);
    if (!random(3)) { status[i] = 1 + random(2); m.status = ["", "brn", "par"][status[i]]; }
    for (const k of stats) m.boosts[k] = random(2) ? 0 : random(13) - 6;
    boosts.push({...m.boosts});
  });
  const walls = [random(4) ? 0 : 1, random(4) ? 0 : 1];
  if (walls[0]) b.p2.sideConditions.reflect = {id: "reflect", target: b.p2, duration: 5};
  if (walls[1]) b.p2.sideConditions.lightscreen = {id: "lightscreen", target: b.p2, duration: 5};
  const crit = !["battlearmor", "shellarmor"].includes(d.ability) && !random(4) ? 1 : 0;
  const fire = a.ability === "flashfire" && random(2) ? 1 : 0;
  if (fire) a.volatiles.flashfire = {id: "flashfire", target: a};
  move.willCrit = !!crit;
  b.random = () => roll;
  b.setActiveMove(move, a, d);
  const damage = b.actions.getDamage(a, d, move, true) || 0;
  const side = (m, i) => ["SPECIES_" + m.species.id, "ABILITY_" + m.ability, "ITEM_" + (m.item || "none"), "TYPE_" + m.types[0].toLowerCase(),
    "TYPE_" + (m.types[1] || m.types[0]).toLowerCase(), m.level, m.hp, m.maxhp, ...stats.map(k => m.storedStats[k]),
    ...stats.map(k => boosts[i][k]), status[i]];
  console.log(["MOVE_" + move.id, ...side(a, 0), ...side(d, 1), w, ...walls, crit, fire, roll, damage].join(" "));
  b.destroy();
}

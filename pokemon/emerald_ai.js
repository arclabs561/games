// Bounded Emerald-inspired opponent. This is not the cartridge AI interpreter.
// Sources: pret/pokeemerald battle_ai_switch_items.c and battle_ai_scripts.s.
// Uses public species/status/HP and own stats. Omits trainer flag differences,
// move history, exact AI damage rolls, most viability scripts and ability guesses.
// Its scores approximate CheckBadMove and TryToFaint; they do not reproduce RNG.
"use strict";
const id = (x) =>
  String(x)
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");
const special = new Set([
  "Fire",
  "Water",
  "Electric",
  "Grass",
  "Ice",
  "Psychic",
  "Dragon",
  "Dark",
]);
function knownAbility(p) {
  const a = [...new Set(Object.values(p.species.abilities || {}).map(id))];
  return a.length === 1 ? a[0] : "";
}
function effectiveness(dex, m, foe) {
  if (m.id === "struggle") return 1;
  if (!dex.getImmunity(m.type, foe.species)) return 0;
  const a = knownAbility(foe);
  if (
    (a === "levitate" && m.type === "Ground") ||
    (a === "voltabsorb" && m.type === "Electric" && m.id !== "thunderwave") ||
    (a === "waterabsorb" && m.type === "Water") ||
    (a === "flashfire" && m.type === "Fire" && foe.status !== "frz")
  )
    return 0;
  const e = 2 ** dex.getEffectiveness(m.type, foe.species);
  return a === "wonderguard" && m.category !== "Status" && e <= 1 ? 0 : e;
}
function damage(side, me, foe, m) {
  const e = effectiveness(side.battle.dex, m, foe);
  if (!e || m.category === "Status") return 0;
  if (m.damage === "level") return me.level;
  if (typeof m.damage === "number") return m.damage;
  if (m.ohko) return 0; // OHKO choice remains possible at neutral score.
  const spa = special.has(m.type),
    atk = spa ? "spa" : "atk",
    def = spa ? "spd" : "def";
  const defense =
    Math.floor(((2 * foe.species.baseStats[def] + 31) * foe.level) / 100) + 5;
  const attack = me.getStat(atk);
  let power = m.basePower || 0;
  if (m.id === "return")
    power = Math.floor(((me.set.happiness ?? 255) * 10) / 25);
  if (m.id === "frustration")
    power = Math.floor(((255 - (me.set.happiness ?? 255)) * 10) / 25);
  if (!power) return 0;
  let value =
    ((((2 * me.level) / 5 + 2) * power * attack) / defense / 50 + 2) * e;
  if (me.species.types.includes(m.type)) value *= 1.5;
  if (!spa && me.status === "brn" && me.ability !== "guts") value *= 0.5;
  const weather = side.battle.field?.weather;
  if (["Fire", "Water"].includes(m.type)) {
    if (weather === "raindance") value *= m.type === "Water" ? 1.5 : 0.5;
    if (weather === "sunnyday") value *= m.type === "Fire" ? 1.5 : 0.5;
  }
  return value * 0.925;
}
function choose(side, rng, trainerId) {
  if (!Number.isInteger(trainerId)) throw Error("Trainer ID required");
  const req = side.activeRequest;
  if (!req || req.wait) return null;
  const me = side.active[0],
    foe = side.foe.active[0],
    dex = side.battle.dex;
  const bench = side.pokemon
    .map((p, i) => [p, i])
    .filter(([p]) => p.hp > 0 && !p.fainted && !p.isActive);
  const pick = (xs) =>
    xs[Math.min(xs.length - 1, Math.floor(rng() * xs.length))];
  if (req.forceSwitch?.some(Boolean)) {
    if (!bench.length) return "pass";
    return "switch " + (pick(bench)[1] + 1);
  }
  const active = req.active?.[0];
  if (!active) return null;
  const moves = active.moves
    .map((m, i) => [dex.moves.get(m.id), i, m])
    .filter(([, , m]) => !m.disabled && m.pp !== 0);
  if (!moves.length) return "move 1"; // Showdown exposes Struggle as the legal request.
  if (!active.trapped && !me.trapped && bench.length) {
    const perish = me.volatiles?.perishsong?.duration === 1;
    const cure =
      me.status === "slp" &&
      me.ability === "naturalcure" &&
      me.hp >= me.maxhp / 2 &&
      rng() < 0.5;
    const wg =
      knownAbility(foe) === "wonderguard" &&
      !moves.some(([m]) => damage(side, me, foe, m) > 0);
    const capable = bench.filter(([p]) =>
      p.moveSlots.some((v) => damage(side, p, foe, dex.moves.get(v.id)) > 0),
    );
    if (perish || cure || (wg && capable.length && rng() < 2 / 3))
      return "switch " + (pick(wg && capable.length ? capable : bench)[1] + 1);
  }
  const hp =
    foe.species.name === "Shedinja"
      ? 1
      : Math.floor(((2 * foe.species.baseStats.hp + 31) * foe.level) / 100) +
        foe.level +
        10;
  const hpFraction = Math.ceil((100 * foe.hp) / foe.maxhp) / 100;
  const scored = moves.map(([m, i]) => {
    let score = 100;
    const d = damage(side, me, foe, m);
    if (!effectiveness(dex, m, foe)) score -= 10;
    if (d >= hp * hpFraction) score += m.priority > 0 ? 6 : 4;
    else if (effectiveness(dex, m, foe) >= 4 && rng() >= 80 / 256) score += 2;
    if (m.status && foe.status) score -= 10;
    if (m.heal || m.id === "rest") {
      if (me.hp === me.maxhp) score -= 10;
      else if (me.hp < me.maxhp / 2) score += 2;
    }
    if (
      m.boosts &&
      Object.entries(m.boosts).every(
        ([k, v]) => v <= 0 || (me.boosts[k] || 0) >= 6,
      )
    )
      score -= 10;
    if (m.id === "protect" && me.volatiles?.stall) score -= 2;
    return [score, i];
  });
  const best = Math.max(...scored.map((v) => v[0]));
  return "move " + (pick(scored.filter((v) => v[0] === best))[1] + 1);
}
module.exports = { choose, effectiveness, damage };

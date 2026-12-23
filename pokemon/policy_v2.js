// Gen III observable-information helpers for the next policy version.
"use strict";
const normalize = (s) => (s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
const speciesAbility = new WeakMap();
function knownAbility(pokemon, own = false) {
  if (own) return normalize(pokemon.ability);
  // Do not inspect the opponent's actual ability field.
  if (speciesAbility.has(pokemon.species))
    return speciesAbility.get(pokemon.species);
  const possibilities = [
    ...new Set(Object.values(pokemon.species.abilities).map(normalize)),
  ];
  const value = possibilities.length === 1 ? possibilities[0] : "";
  speciesAbility.set(pokemon.species, value);
  return value;
}
function visibleHPFraction(pokemon) {
  // pret battle_interface.c GetScaledHPFraction for the P20 human policy.
  if (pokemon.battle?.emeraldBar)
    return pokemon.hp ? Math.max(1, Math.floor(48*pokemon.hp/pokemon.maxhp))/48 : 0;
  return Math.ceil((100 * pokemon.hp) / pokemon.maxhp) / 100;
}
function moveImmune(dex, move, defender, ownDefender = false) {
  const ability = knownAbility(defender, ownDefender);
  if (
    (move.category !== "Status" || move.id === "thunderwave") &&
    !dex.getImmunity(move.type, defender.species)
  )
    return true;
  if (move.type === "Ground" && ability === "levitate") return true;
  if (
    move.type === "Electric" &&
    ability === "voltabsorb" &&
    move.id !== "thunderwave"
  )
    return true;
  if (move.type === "Water" && ability === "waterabsorb") return true;
  if (
    move.type === "Fire" &&
    ability === "flashfire" &&
    defender.status !== "frz"
  )
    return true;
  if (move.flags?.sound && ability === "soundproof") return true;
  if (
    move.category !== "Status" &&
    ability === "wonderguard" &&
    dex.getEffectiveness(move.type, defender.species) <= 0
  )
    return true;
  if (move.status === "slp" && ["insomnia", "vitalspirit"].includes(ability))
    return true;
  if (move.status === "par" && ability === "limber") return true;
  if (move.status === "psn" || move.status === "tox") {
    if (ability === "immunity" || !dex.getImmunity("psn", defender.species))
      return true;
  }
  if (
    move.status === "brn" &&
    (ability === "waterveil" || !dex.getImmunity("brn", defender.species))
  )
    return true;
  return false;
}
function burnMultiplier(attacker, ownAttacker = false) {
  return attacker.status === "brn" &&
    knownAbility(attacker, ownAttacker) !== "guts"
    ? 0.5
    : 1;
}
function inferredAttackMultiplier(attacker, ownAttacker = false) {
  // Own getStat already applies Guts. This multiplier is for estimated foes.
  return !ownAttacker && attacker.status && knownAbility(attacker) === "guts"
    ? 1.5
    : 1;
}
function canInflictStatus(dex, move, defender, ownDefender = false) {
  return (
    !!move.status &&
    !defender.status &&
    !moveImmune(dex, move, defender, ownDefender)
  );
}
module.exports = {
  knownAbility,
  visibleHPFraction,
  moveImmune,
  burnMultiplier,
  inferredAttackMultiplier,
  canInflictStatus,
};

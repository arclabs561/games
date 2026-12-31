"use strict";
// The historical P70 module is also an input to the running ordered-trio census.
// Keep its results reproducible and correct the estimate at the live player boundary.
const base = require("./emerald_player");
const options = {remember:true, dynamicMoves:true, buildAware:true};
const reply = new Map([["counter", "Physical"], ["mirrorcoat", "Special"]]);
const absorption = new Map([["Water Absorb","Water"], ["Volt Absorb","Electric"], ["Flash Fire","Fire"]]);

// Trust public activation messages only for the current stay on the field.
function revealedAbsorption(side) {
  const log = side.battle.log, prefix = side.foe.id + "a:";
  for (let i = log.length - 1; i >= 0; i--) {
    if (!log[i].includes(prefix)) continue;
    const [, event, target, ...args] = log[i].split("|");
    if (!target?.startsWith(prefix)) continue;
    if (["switch", "drag", "replace", "-ability", "-endability", "-transform"].includes(event)) break;
    if (!["-immune", "-heal", "-activate"].includes(event)) continue;
    for (const field of args) {
      const name = field.match(/^(?:\[from\] )?ability: (.+)$/)?.[1];
      if (absorption.has(name)) return absorption.get(name);
    }
  }
  return null;
}

function damage(battle, attacker, defender, move, own = true, weather = battle.field.weather, flags = options) {
  if (!reply.has(move.id) || !flags.dynamicMoves)
    return base.damage(battle, attacker, defender, move, own, weather, flags);
  if (!defender.lastMove || !battle.dex.getImmunity(move.type, defender.species)) return 0;
  const last = battle.dex.moves.get(defender.lastMove.id);
  if (reply.has(last.id) || last.category !== reply.get(move.id)) return 0;
  // Condition on a repeat of the public attack. Substitute and a switch can still foil it.
  const amount = base.damage(battle, defender, attacker, last, !own, weather, flags);
  if (own && amount >= attacker.hp) return 0;
  return 2 * amount;
}

// Up to Generation 7, Slow Start halves an attack after a look at the move. The base policy asks for the stat without one,
// so say which category the stat is for.
function unhurried(battle, what) {
  const run = battle.runEvent, moves = {ModifyAtk: "tackle", ModifySpA: "watergun"};
  battle.runEvent = function (event, target, source, effect, ...more) {
    return run.call(this, event, target, source, effect || (moves[event] && this.dex.moves.get(moves[event])), ...more);
  };
  try { return what(); } finally { delete battle.runEvent; }
}

function first(side) {
  return side.pokemon.some(p => p.ability === "slowstart") ? unhurried(side.battle, () => base.choose(side, options))
    : base.choose(side, options);
}

// This player's choices must not change: older results were played with it.
function choose(side) {
  return reconsider(side, first(side), {absorption: false});
}
// The same player, but it stops using a type the foe has been seen to absorb.
function chooseSeen(side) {
  return reconsider(side, first(side));
}

function reconsider(side, usual, {absorption = true, absorptionOnly = false} = {}) {
  if (!usual?.startsWith("move ")) return usual;
  const me = side.active[0], foe = side.foe.active[0], b = side.battle;
  const moves = side.activeRequest.active[0].moves;
  const selected = Number(usual.slice(5)) - 1;
  const chosen = b.dex.moves.get(moves[selected].id);
  // Preserve setup, switching, status and healing decisions from the base policy.
  if (chosen.category === "Status") return usual;
  const absorbed = absorption ? revealedAbsorption(side) : null;
  const blocked = move => {
    if (!absorbed || (absorbed === "Fire" && foe.status === "frz")) return false;
    if (move.id === "hiddenpower") return me.hpType === absorbed;
    if (move.id === "weatherball") {
      const type = {raindance:"Water", sunnyday:"Fire"}[b.field.weather];
      return type === absorbed && !["cloudnine", "airlock"].includes(me.ability);
    }
    return move.type === absorbed;
  };
  const avoid = blocked(chosen);
  if (absorptionOnly && !avoid) return usual;
  if (!avoid && !moves.some(m => reply.has(m.id) && !m.disabled && m.pp !== 0)) return usual;
  let best = usual, score = avoid ? 0 : damage(b, me, foe, chosen);
  for (const [i, slot] of moves.entries()) {
    if (i === selected || slot.disabled || slot.pp === 0) continue;
    const move = b.dex.moves.get(slot.id);
    if (blocked(move) || (!avoid && !reply.has(chosen.id) && !reply.has(move.id))) continue;
    const value = damage(b, me, foe, move);
    if (value > score) { score = value; best = "move " + (i + 1); }
  }
  return best;
}
module.exports = {choose, chooseSeen, damage, reconsider};

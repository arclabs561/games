"use strict";
// The historical P70 module is also an input to the running ordered-trio census.
// Keep its results reproducible and correct the estimate at the live player boundary.
const base = require("./emerald_player");
const options = {remember:true, dynamicMoves:true, buildAware:true};
const reply = new Map([["counter", "Physical"], ["mirrorcoat", "Special"]]);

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

function choose(side) {
  const usual = side.pokemon.some(p => p.ability === "slowstart") ? unhurried(side.battle, () => base.choose(side, options))
    : base.choose(side, options);
  if (!usual?.startsWith("move ")) return usual;
  const me = side.active[0], foe = side.foe.active[0], b = side.battle;
  const moves = side.activeRequest.active[0].moves;
  const selected = Number(usual.slice(5)) - 1;
  const chosen = b.dex.moves.get(moves[selected].id);
  // Preserve setup, switching, status and healing decisions from the base policy.
  if (chosen.category === "Status" || !moves.some(m => reply.has(m.id) && !m.disabled && m.pp !== 0))
    return usual;
  let best = usual, score = damage(b, me, foe, chosen);
  for (const [i, slot] of moves.entries()) {
    if (i === selected || slot.disabled || slot.pp === 0) continue;
    const move = b.dex.moves.get(slot.id);
    if (!reply.has(chosen.id) && !reply.has(move.id)) continue;
    const value = damage(b, me, foe, move);
    if (value > score) { score = value; best = "move " + (i + 1); }
  }
  return best;
}
module.exports = {choose, damage};

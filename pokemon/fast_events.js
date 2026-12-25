"use strict";
// Most of a simulated battle goes on asking every effect whether it reacts to an event.
// Nearly all say no. Remember which events each effect names, and which no effect names at
// all, and look up handlers only when one does. The handlers found are the engine's own, in
// the engine's order.
const named = new WeakMap(), used = new WeakMap(), spelled = new WeakMap();
const PLAIN = new Set(["BeforeTurn", "Update", "Weather", "WeatherChange", "TerrainChange"]);

function events(effect) {
  let names = named.get(effect);
  if (!names) {
    names = new Set();
    for (const k in effect) if (k.startsWith("on") && effect[k] !== undefined) names.add(k);
    named.set(effect, names);
  }
  return names;
}
// Every event some ability, item, move, condition or species of this game reacts to.
function known(dex) {
  let names = used.get(dex);
  if (!names) {
    names = new Set(["onSwitchIn"]);
    const note = effect => { if (effect) for (const k in effect) if (k.startsWith("on")) names.add(k); };
    for (const kind of ["Abilities", "Items", "Moves", "Conditions", "Pokedex"]) for (const x of Object.values(dex.data[kind])) { note(x); note(x.condition); }
    used.set(dex, names);
  }
  return names;
}
// The five spellings of an event, or null where nothing reacts.
function spell(dex, event) {
  let all = spelled.get(dex);
  if (!all) spelled.set(dex, all = new Map());
  let names = all.get(event);
  if (!names) {
    const some = known(dex), say = x => some.has(x + event) ? x + event : null, near = !PLAIN.has(event);
    names = {raw: "on" + event, on: say("on"), ally: near && say("onAlly"), any: near && say("onAny"), foe: near && say("onFoe"), source: near && say("onSource")};
    all.set(event, names);
  }
  return names;
}
function install({Battle, Pokemon}) {
  const proto = Battle.prototype;
  if (Object.hasOwn(proto, "fastEvents")) return;
  proto.fastEvents = true;
  const one = proto.findPokemonEventHandlers, all = proto.findEventHandlers;
  proto.findPokemonEventHandlers = function (pokemon, name, getKey) {
    // Switching in also runs start events, and timed effects count without a handler.
    if (getKey || name === "onSwitchIn") return one.call(this, pokemon, name, getKey);
    if (events(pokemon.getStatus()).has(name) || events(pokemon.getAbility()).has(name) || events(pokemon.getItem()).has(name) ||
        events(pokemon.baseSpecies).has(name)) return one.call(this, pokemon, name);
    for (const id in pokemon.volatiles) if (events(this.dex.conditions.getByID(id)).has(name)) return one.call(this, pokemon, name);
    for (const id in pokemon.side.slotConditions[pokemon.position])
      if (events(this.dex.conditions.getByID(id)).has(name)) return one.call(this, pokemon, name);
    return [];
  };
  proto.findEventHandlers = function (target, event, source) {
    if (!(target instanceof Pokemon)) return all.call(this, target, event, source);
    const n = spell(this.dex, event), out = [];
    const add = (pokemon, name) => { if (name) for (const h of this.findPokemonEventHandlers(pokemon, name)) out.push(h); };
    if (target.isActive || source?.isActive) {
      add(target, n.on);
      if (n.ally || n.any) for (const p of target.alliesAndSelf()) { add(p, n.ally); add(p, n.any); }
      if (n.foe || n.any) for (const p of target.foes()) { add(p, n.foe); add(p, n.any); }
    }
    if (source) add(source, n.source);
    // The engine asks the sides only on behalf of a Pokémon in play.
    const own = target.side, sides = target.isActive || source?.isActive ? this.sides : [];
    for (const side of sides) if (side.n < 2 || !side.allySide) {
      const name = side === own || side === own.allySide ? n.on : n.foe;
      if (name) for (const h of this.findSideEventHandlers(side, name)) out.push(h);
      if (n.any) for (const h of this.findSideEventHandlers(side, n.any)) out.push(h);
    }
    if (n.on) for (const h of this.findFieldEventHandlers(this.field, n.on)) out.push(h);
    for (const h of this.findBattleEventHandlers(n.raw)) out.push(h);
    return out;
  };
}
module.exports = {install};

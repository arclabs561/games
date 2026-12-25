"use strict";
// Runs a generated player and shows it only what a real player could see. Reading or
// changing anything else ends its trial, so a program cannot win by looking at hidden sets.
const fs = require("node:fs");
const BANNED = /\b(require|process|global|globalThis|Function|eval|import|constructor|__proto__|prototype|Reflect|Proxy|Date|WebAssembly|fetch|setTimeout|setInterval|console|async|await)\b|Math\s*\.\s*random|Math\s*\[|\\u/;
const FOE = new Set("name species baseSpecies level gender types hp maxhp status boosts volatiles fainted isActive side getTypes hasType position".split(" "));
const OWN = new Set([...FOE, ..."set moveSlots baseMoveSlots storedStats item ability baseAbility lastItem hpType hpPower happiness trapped activeTurns getStat".split(" ")]);
const SHOWN = new Set(("substitute confusion leechseed torment taunt encore disable attract curse nightmare focusenergy partiallytrapped perishsong yawn " +
  "ingrain mustrecharge reflect lightscreen foresight protect detect endure charge destinybond twoturnmove uproar bide rage minimize defensecurl mist imprison").split(" "));
const flat = o => Object.fromEntries(Object.entries(o || {}).filter(([, v]) => v === null || typeof v !== "object" && typeof v !== "function"));

function load(path) {
  // Text in quotes stays whole, so "//" inside it hides nothing. What runs is exactly what was checked.
  const TEXT = /("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\[\s\S]|[^`\\])*`)|\/\/.*|\/\*[\s\S]*?\*\//g;
  const code = fs.readFileSync(path, "utf8").replace(TEXT, (all, quoted) => quoted ?? " " + all.replace(/[^\n]/g, ""));
  const bad = BANNED.exec(code);
  if (bad) throw Error("Banned word: " + bad[0]);
  // Every program in a battle shares this object, so none may change it.
  Object.freeze(Math);
  const vm = require("node:vm");
  const make = vm.runInThisContext("(function(module, exports, require, process, globalThis, global, console, fetch){" + code + "\n})", {filename: path});
  return () => { const m = {exports: {}}; make(m, m.exports); return m.exports; };
}
function player(fresh) {
  const mod = fresh(), views = new WeakMap(), logs = new WeakMap(), foul = [];
  const no = what => { foul.push(what); throw Error("Not visible: " + what); };
  function wrap(real, label, read) {
    if (!views.has(real)) views.set(real, new Proxy({}, {
      get: (_, k) => typeof k === "symbol" || k === "toJSON" ? undefined : read(k, () => no(label + "." + String(k))),
      has: (_, k) => no(label + " in " + String(k)), ownKeys: () => no("keys of " + label),
      set: (_, k) => no("write to " + label + "." + String(k)), deleteProperty: () => no("delete"), defineProperty: () => no("define")}));
    return views.get(real);
  }
  function mon(p, mine, own) {
    return wrap(p, own ? "own Pokémon" : "opponent", (k, stop) => {
      if (!(own ? OWN : FOE).has(k)) return stop();
      if (k === "side") return side(p.side, mine);
      if (k === "getStat") return (...a) => p.getStat(...a);
      if (k === "getTypes") return () => p.getTypes().slice();
      if (k === "hasType") return x => p.hasType(x);
      if (!own && k === "maxhp") return 48;
      if (!own && k === "hp") return Math.ceil(48 * p.hp / p.maxhp);
      if (k === "volatiles") return Object.fromEntries(Object.keys(p.volatiles).filter(x => own || SHOWN.has(x)).map(x => [x, x === "confusion" ? {} : own ? flat(p.volatiles[x]) : {}]));
      if (k === "moveSlots" || k === "baseMoveSlots") return p[k].map(x => ({...x}));
      if (k === "types") return p.types.slice();
      if (k === "set") return structuredClone(p.set);
      if (k === "boosts" || k === "storedStats") return {...p[k]};
      return p[k];
    });
  }
  function side(s, mine) {
    const own = s === mine;
    return wrap(s, own ? "side" : "opposing side", (k, stop) => {
      if (k === "foe") return side(s.foe, mine);
      if (k === "battle") return battle(s.battle);
      if (k === "active") return s.active.map(p => p && mon(p, mine, own));
      // The opponent's bench is unknown until it appears.
      if (k === "pokemon") return s.pokemon.filter(p => own || p.isActive || p.previouslySwitchedIn).map(p => mon(p, mine, own));
      if (k === "sideConditions") return Object.fromEntries(Object.entries(s.sideConditions).map(([x, v]) => [x, {layers: v.layers || 1}]));
      if (["id", "n", "name", "pokemonLeft"].includes(k)) return s[k];
      if (own && k === "activeRequest") return structuredClone(s.activeRequest);
      return stop();
    });
  }
  function battle(b) {
    const dex = {gen: b.gen, getImmunity: (...a) => b.dex.getImmunity(...a), getEffectiveness: (...a) => b.dex.getEffectiveness(...a)};
    for (const k of ["moves", "species", "items", "abilities", "natures", "types"]) dex[k] = {get: x => b.dex[k].get(x)};
    return wrap(b, "battle", (k, stop) => {
      if (k === "dex") return dex;
      if (k === "field") return {weather: b.field.weather, effectiveWeather: () => b.field.effectiveWeather()};
      if (k === "turn" || k === "gen") return b[k];
      if (k === "log") {
        // After "|split|" comes a private line with exact HP, then the public one.
        const l = logs.get(b) || {at: 0, out: []};
        for (; l.at < b.log.length; l.at++) if (b.log[l.at].startsWith("|split|")) l.at++; else l.out.push(b.log[l.at]);
        logs.set(b, l);
        return l.out.slice();
      }
      return stop();
    });
  }
  // A general player exports `act` and gets the rulebook's numbers in place of the battle.
  const pick = mod.act ? require("./rulebook").general(mod.act) : mod.choose;
  const choose = real => {
    const answer = pick(side(real, real));
    if (foul.length) throw Error("Not visible: " + foul[0]);
    if (answer !== null && typeof answer !== "string") throw Error("Command is not text");
    return answer;
  };
  return choose;
}
module.exports = {load, player};

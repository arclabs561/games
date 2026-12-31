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

// Programs share JavaScript's own objects with the battle. A program that could replace Array's `push` could catch the
// battle and read the hidden team, so everything reachable from these names is frozen. Errors keep their names writable,
// as Node and Showdown set them.
let hard = false;
function harden() {
  if (hard) return;
  hard = true;
  const seen = new Set([Error.prototype]), names = ("Object Function Array Boolean String Symbol Number BigInt Math JSON Date Promise RegExp Error AggregateError EvalError RangeError " +
    "ReferenceError SyntaxError TypeError URIError ArrayBuffer SharedArrayBuffer Atomics DataView Uint8Array Uint8ClampedArray Uint16Array Uint32Array BigUint64Array Int8Array Int16Array " +
    "Int32Array BigInt64Array Float32Array Float64Array Map Set WeakMap WeakSet WeakRef FinalizationRegistry Intl Iterator Proxy Reflect").split(" ");
  const todo = names.map(k => globalThis[k]);
  todo.push(...[[][Symbol.iterator](), new Map().entries(), new Set().values(), ""[Symbol.iterator](), "".matchAll(/x/g), function* () {}, async function* () {}, async () => {}].map(Object.getPrototypeOf));
  while (todo.length) {
    const o = todo.pop();
    if (o === null || (typeof o !== "object" && typeof o !== "function") || seen.has(o)) continue;
    seen.add(o);
    todo.push(Object.getPrototypeOf(o));
    for (const d of Object.values(Object.getOwnPropertyDescriptors(o))) todo.push(d.value, d.get, d.set);
    Object.freeze(o);
  }
  for (const k of [...names, ..."parseInt parseFloat isNaN isFinite structuredClone".split(" ")]) Object.defineProperty(globalThis, k, {value: globalThis[k], writable: false, configurable: false});
}
// The most loop rounds and function calls one choice may take. A count, unlike a clock, stops a runaway program at the
// same place on a busy machine and on an idle one.
const LIMIT = 1e7;
// The same program with a count at the start of every loop round and every function.
function counted(code) {
  const acorn = require("node:module").createRequire(process.argv[2] + "/")("acorn"), marks = [];
  const mark = (n, open, close) => { marks.push([n.start, 1, marks.length, open], [n.end, 0, -marks.length, close]); };
  const visit = n => {
    if (Array.isArray(n)) return n.forEach(visit);
    if (typeof n?.type !== "string") return;
    if (/Function/.test(n.type) && n.body.type !== "BlockStatement") mark(n.body, "($step(),(", "))");
    else if (/Function|^(For|While|DoWhile)/.test(n.type)) mark(n.body, "{$step();", "}");
    Object.values(n).forEach(visit);
  };
  visit(acorn.parse(code, {ecmaVersion: "latest", sourceType: "script", allowReturnOutsideFunction: true}));
  // Where marks meet, inner ones close first and outer ones open first.
  let out = "", at = 0;
  for (const [place, , , text] of marks.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2])) { out += code.slice(at, place) + text; at = place; }
  return out + code.slice(at);
}

// With `rate`, the program tells it how it rated each action: rate(action, value).
function load(path, rate) {
  // Text in quotes stays whole, so "//" inside it hides nothing. What runs is what was checked, plus the counts.
  const TEXT = /("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\[\s\S]|[^`\\])*`)|\/\/.*|\/\*[\s\S]*?\*\//g;
  const code = fs.readFileSync(path, "utf8").replace(TEXT, (all, quoted) => quoted ?? " " + all.replace(/[^\n]/g, ""));
  const bad = BANNED.exec(code) || /\$(step|rate)\b/.exec(code);
  if (bad) throw Error("Banned word: " + bad[0]);
  harden();
  const vm = require("node:vm");
  // In strict code `this` never means the global object, which holds everything the ban keeps out.
  const make = vm.runInThisContext("(function(module, exports, require, process, globalThis, global, console, fetch, $step, $rate){\"use strict\";" + counted(rate ? code.replace(/if \((v [<>]=? top)\) \{/g, "$$rate(k, v); if ($1) {") : code) + "\n})", {filename: path});
  return () => {
    const m = {exports: {}}; let steps = 0;
    const step = () => { if (++steps > LIMIT) throw Error("Too much work for one choice"); };
    make(m, m.exports, ...Array(6), step, rate);
    for (const k of ["act", "choose"]) {
      const f = m.exports[k];
      // Checked once more at the end, in case the program caught the error.
      if (typeof f === "function") m.exports[k] = (...a) => { steps = 0; const answer = f(...a); step(); return answer; };
    }
    return m.exports;
  };
}
// A state or a request holds plain data only, each object in one place, so this gives what structuredClone gives, sooner.
function copy(x) {
  if (x === null || typeof x !== "object") return x;
  if (Array.isArray(x)) return x.map(copy);
  const out = {};
  for (const k in x) out[k] = copy(x[k]);
  return out;
}
// The game's data on a name. It never changes, but the simulator works out the name anew each time.
const data = new WeakMap();
function looked(table, name) {
  if (!data.has(table)) data.set(table, new Map());
  const known = data.get(table);
  if (!known.has(name)) known.set(name, table.get(name));
  return known.get(name);
}
// One number from 0 to 1 for each choice of a side, by which a program can choose by lot. It follows from the seed of the battle, so a battle can be played again,
// and a program that is compared with another gets the same. The opponent cannot ask for it. A copy of a battle for looking ahead needs a seed of its own (`ahead.js`).
function luck(side) {
  const b = side.battle, fallen = b.sides.map(s => s.pokemonLeft).join();
  let h = 2166136261;
  for (const c of [b.prngSeed, side.id, b.turn, b.requestState, fallen].join("|")) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  for (const [shift, by] of [[16, 0x85ebca6b], [13, 0xc2b2ae35]]) h = Math.imul(h ^ h >>> shift, by);
  return Math.floor(((h ^ h >>> 16) >>> 0) / 4294967296 * 1000) / 1000;
}
function player(fresh, make) {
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
      if (own && k === "activeRequest") return copy(s.activeRequest);
      if (own && k === "luck") return luck(s);
      return stop();
    });
  }
  function lookup(b) {
    const dex = {gen: b.gen, getImmunity: (...a) => b.dex.getImmunity(...a), getEffectiveness: (...a) => b.dex.getEffectiveness(...a)};
    for (const k of ["moves", "species", "items", "abilities", "natures", "types"]) dex[k] = {get: x => looked(b.dex[k], x)};
    return dex;
  }
  function battle(b) {
    let dex;
    return wrap(b, "battle", (k, stop) => {
      if (k === "dex") return dex ||= lookup(b);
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
  const rules = require("./rulebook"), pick = make ? make(mod.act, side) : mod.act ? rules.general(mod.act) : mod.choose;
  const choose = real => {
    const answer = pick(side(real, real));
    if (foul.length) throw Error("Not visible: " + foul[0]);
    if (answer !== null && typeof answer !== "string") throw Error("Command is not text");
    return answer;
  };
  // For looking ahead, a general player can say what it noted and go on in a copy of the battle.
  return Object.assign(choose, {options: pick.options, memory: real => rules.recall(side(real, real)), took: (real, option) => pick.took(side(real, real), option),
    fork: (from, to, option) => player(fresh, (act, view) => pick.fork(act, side(from, from), view(to, to), option))});
}
// The hand-written players by name, as paths from this folder.
const OLD = {plan: "../plan_player", estimate: "../generation_policy", gen3: "../tactical_retaliation"};
module.exports = {load, player, looked, copy, OLD};

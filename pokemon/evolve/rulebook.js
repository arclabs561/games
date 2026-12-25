"use strict";
// The rulebook: what each legal action does, as numbers. It is the only layer that knows moves,
// Pokémon, items or abilities by name. A general player receives `look(side)` and nothing else,
// so it can only learn patterns that hold for any team and any game. The damage and tracking
// code comes from P126's best player. All of it reads the guarded view, never hidden facts.
const memory = new WeakMap();
const SPECIAL = ["Fire","Water","Grass","Electric","Ice","Psychic","Dragon","Dark"];
const id = x => String(x).toLowerCase().replace(/[^a-z0-9]/g, "");
const stage = n => (n >= 0 ? (2 + n) / 2 : 2 / (2 - n));

// An item or ability becomes public when the game names it. An empty item is one used up.
function announced(m, f, foe) {
  const of = f.find(x => x.startsWith("[of] ")), owner = of ? of.slice(5) : f[2];
  const note = (who, kind, name) => { if (who?.startsWith(foe)) m[kind].set(who, id(name)); };
  if (f[1] === "-ability") note(f[2], "abilities", f[3]);
  for (const x of f.slice(3)) {
    const hit = /^(?:\[from\] )?(ability|item): (.+)$/.exec(x);
    if (hit) note(x.startsWith("[from]") ? owner : f[2], hit[1] === "item" ? "items" : "abilities", hit[2]);
  }
  if (f[1] === "-item") note(f[2], "items", f[3]);
  if (f[1] === "-enditem") note(f[2], "items", "");
}
function watch(side) {
  // Read only announced events, never the opponent's request or set.
  let m = memory.get(side);
  if (!m) memory.set(side, m = {at: 0, foe: "", seen: new Map(), nap: new Map(), items: new Map(), abilities: new Map(), last: "", mine: "", switched: -9, protect: -9});
  // Turns of poison or sleep since each Pokémon came in, and what its Hidden Power could be.
  m.tox ||= new Map(); m.slept ||= new Map(); m.hp ||= new Map();
  // What real hits showed about each opponent: its strength (off) and bulk (def) against our guesses.
  m.off ||= new Map(); m.def ||= new Map(); m.pct ||= new Map(); m.stages ||= new Map(); m.used ||= new Set(); m.noband ||= new Set();
  const log = side.battle.log, foe = side.foe.id + "a: ";
  for (; m.at < log.length; m.at++) {
    const f = log[m.at].split("|");
    announced(m, f, foe);
    measure(side, m, f);
    if (m.probe) readProbe(side, m, f);
    if (["switch", "drag"].includes(f[1])) m.tox.delete(f[2]);
    if (f[1] === "-damage" && f.includes("[from] psn")) m.tox.set(f[2], (m.tox.get(f[2]) || 0) + 1);
    if (f[1] === "-status" && f[3] === "slp") m.slept.set(f[2], {n: 0, rest: f.some(x => x.includes("Rest"))});
    if (f[1] === "cant" && f[3] === "slp" && m.slept.has(f[2])) m.slept.get(f[2]).n++;
    // Count the turns our Rest has used: Sleep Talk fails on the turn the user wakes.
    if (f[2]?.startsWith(side.id + "a: ")) {
      if (f[1] === "-status" && f[3] === "slp") m.nap.set(f[2], f.some(x => x.includes("Rest")) ? 0 : -9);
      if (f[1] === "cant" && f[3] === "slp" && m.nap.has(f[2])) m.nap.set(f[2], m.nap.get(f[2]) + 1);
    }
    if (!f[2]?.startsWith(foe)) continue;
    if (["switch", "drag"].includes(f[1])) { m.foe = f[2]; m.last = ""; }
    if (f[1] === "move" && !f.some(x => x.startsWith("[from]"))) {
      if (!m.seen.has(f[2])) m.seen.set(f[2], new Map());
      const uses = m.seen.get(f[2]), k = id(f[3]);
      uses.set(k, (uses.get(k) || 0) + 1);
      if (k === "hiddenpower") {
        const target = side.pokemon.find(p => f[4]?.endsWith(": " + p.name));
        if (target) m.probe = {who: f[2], on: f[4], name: target.name};
      }
      m.last = k;
    }
  }
  return m;
}
const TYPES = ["Bug","Dark","Dragon","Electric","Fighting","Fire","Flying","Ghost","Grass","Ground","Ice","Poison","Psychic","Rock","Steel","Water"];
// The opponent's EVs and Choice Band are never announced, but every hit shows them. Compare the
// HP a hit really took with what our guess of the stats would give.
const ODD = ["hiddenpower","flail","reversal","magnitude","present","counter","mirrorcoat","bide","endeavor","superfang","psywave","eruption","waterspout","pursuit","rollout","furycutter"];
function measure(side, m, f) {
  const b = side.battle, kind = f[1], foeTag = side.foe.id + "a: ", ours = side.id + "a: ";
  const stages = who => { if (!m.stages.has(who)) m.stages.set(who, {atk: 0, def: 0, spa: 0, spd: 0, spe: 0}); return m.stages.get(who); };
  if (kind === "switch" || kind === "drag") {
    m.stages.delete(f[2]); m.pct.set(f[2], parseInt(f[4])); m.swing = null;
    if (f[2].startsWith(foeTag)) m.used.clear();
  } else if (kind === "-boost" || kind === "-unboost") {
    const s = stages(f[2]);
    s[f[3]] = Math.max(-6, Math.min(6, (s[f[3]] || 0) + (kind === "-boost" ? 1 : -1) * +f[4]));
  } else if (kind === "-clearallboost") m.stages.clear();
  else if (kind === "move") {
    m.swing = {from: f[2], on: f[4], move: id(f[3]), crit: false};
    if (f[2].startsWith(foeTag) && !f.some(x => x.startsWith("[from]"))) {
      m.used.add(id(f[3]));
      // Two different moves without leaving rule a Choice Band out.
      if (m.used.size > 1) { m.noband.add(f[2]); if (m.items.get(f[2]) === "choiceband") m.items.delete(f[2]); }
    }
  } else if (kind === "-crit" && m.swing) m.swing.crit = true;
  else if (kind === "-heal" || kind === "-sethp") m.pct.set(f[2], parseInt(f[3]));
  else if (kind === "-damage") {
    const before = m.pct.get(f[2]) ?? 100, now = parseInt(f[3]), s = m.swing;
    m.pct.set(f[2], now);
    if (!s || s.on !== f[2] || s.crit || f.length > 4 || before <= now) return;
    m.swing = null;
    const move = b.dex.moves.get(s.move), theirs = s.from.startsWith(foeTag);
    if (!move.exists || move.category === "Status" || move.basePower <= 1 || move.multihit || ODD.includes(move.id)) return;
    const mine = side.pokemon.find(p => ours + p.name === (theirs ? s.on : s.from));
    const other = side.foe.pokemon.find(p => foeTag + p.name === (theirs ? s.from : s.on));
    if (!mine || !other || (!theirs && !s.from.startsWith(ours))) return;
    const view = (p, who) => ({species: p.species, side: p.side, name: p.name, level: p.level, types: p.types, status: p.status,
      hp: p.hp, maxhp: p.maxhp, boosts: stages(who)});
    const own = {...view(mine, theirs ? s.on : s.from), ability: mine.ability, item: mine.item, happiness: mine.happiness,
      hpType: mine.hpType, hpPower: mine.hpPower, activeTurns: 1, getStat: (x, y, z) => mine.getStat(x, y, z)};
    const them = view(other, theirs ? s.from : s.on);
    const usual = theirs ? damage(b, them, own, move, false, true) : damage(b, own, them, move, true, true);
    const max = theirs ? mine.maxhp : guess(other, "hp", b.gen);
    if (usual < max * 0.08) return;
    const who = theirs ? s.from : s.on, phys = physical(move, b.gen), key = phys ? "phys" : "spec";
    const table = theirs ? m.off : m.def;
    if (!table.has(who)) table.set(who, {phys: 1, spec: 1});
    const c = table.get(who);
    let ratio = (before - now) / 100 * max / usual;
    // A knockout only shows that the hit was at least this strong (for bulk: at most this much).
    if (now === 0 && ratio < c[key]) return;
    if (theirs && phys && b.gen > 2 && ratio > 1.3 && m.used.size === 1 && !m.noband.has(who) && !m.items.has(who)) m.items.set(who, "choiceband");
    if (theirs && phys && m.items.get(who) === "choiceband") ratio /= 1.5;
    c[key] = Math.max(0.75, Math.min(1.4, c[key] + 0.55 * (ratio - c[key])));
  }
}
// The effectiveness message after a Hidden Power narrows its type; a plain hit means neutral.
function readProbe(side, m, f) {
  const q = m.probe, dex = side.battle.dex;
  const target = side.pokemon.find(p => p.name === q.name);
  let seen = null;
  if (f[1] === "-supereffective") seen = 1;
  else if (f[1] === "-resisted") seen = -1;
  else if (f[1] === "-immune") seen = "immune";
  else if (f[1] === "-damage" && f[2] === q.on) seen = 0;
  else if (["move", "switch", "turn", "-miss", "-fail"].includes(f[1])) m.probe = null;
  if (seen === null) return;
  m.probe = null;
  const fits = (m.hp.get(q.who) || TYPES).filter(t => {
    if (!dex.getImmunity(t, target.species)) return seen === "immune";
    return seen !== "immune" && Math.sign(dex.getEffectiveness(t, target.species)) === seen;
  });
  if (fits.length) m.hp.set(q.who, fits);
}
function guess(p, stat, gen) {
  const invested = gen <= 2 ? 30 + 63 : 31 + 40;
  const core = Math.floor((2 * p.species.baseStats[stat] + invested) * p.level / 100);
  return stat === "hp" ? core + p.level + 10 : core + 5;
}
function physical(move, gen) {
  return gen <= 3 ? !SPECIAL.includes(move.type) : move.category === "Physical";
}
function abilityOf(p, own) {
  // Gen 2 has no abilities: its Gengar and Misdreavus are hit by Ground moves.
  if (p.side.battle.gen < 3) return "";
  if (own) return p.ability;
  const told = memory.get(p.side.foe)?.abilities.get(p.side.id + "a: " + p.name);
  if (told) return told;
  const all = [...new Set(Object.values(p.species.abilities).map(id))];
  return all.length === 1 ? all[0] : "";
}
const BOOSTER = {silkscarf:"Normal", pinkbow:"Normal", polkadotbow:"Normal", charcoal:"Fire", mysticwater:"Water", magnet:"Electric",
  miracleseed:"Grass", nevermeltice:"Ice", blackbelt:"Fighting", poisonbarb:"Poison", softsand:"Ground", sharpbeak:"Flying",
  twistedspoon:"Psychic", silverpowder:"Bug", hardstone:"Rock", spelltag:"Ghost", dragonfang:"Dragon", dragonscale:"Dragon",
  blackglasses:"Dark", metalcoat:"Steel"};
const boom = move => move.id === "explosion" || move.id === "selfdestruct";
// Average damage before misses. `own` says whose stats are known exactly.
function damage(b, from, to, move, own, raw) {
  const struggle = move.id === "struggle";
  // Hidden Power's listed type and power are placeholders; its owner carries the real ones.
  const hidden = move.id === "hiddenpower";
  const type = hidden && own ? from.hpType || move.type : move.type;
  // The forced turn of rest after Hyper Beam is offered as a move that is not in the game's data.
  if (move.exists === false) return 0;
  if (move.category === "Status" || (!struggle && !b.dex.getImmunity(type, to.species))) return 0;
  const shield = abilityOf(to, !own);
  if (!struggle && ((shield === "levitate" && type === "Ground") || (shield === "voltabsorb" && type === "Electric") ||
      (shield === "waterabsorb" && type === "Water") || (shield === "flashfire" && type === "Fire"))) return 0;
  if (move.ohko) return shield === "sturdy" ? 0 : (own ? guess(to, "hp", b.gen) : to.maxhp) * 0.3;
  if (move.damage === "level") return from.level;
  if (typeof move.damage === "number") return move.damage;
  const phys = physical(hidden ? {type, category: move.category} : move, b.gen), a = phys ? "atk" : "spa", d = phys ? "def" : "spd";
  const attack = own ? from.getStat(a, true, true) : guess(from, a, b.gen);
  let defense = own ? guess(to, d, b.gen) : to.getStat(d, true, true);
  // Explosion and Self-Destruct halve the target's Defense in these games.
  if (boom(move)) defense /= 2;
  // These fail or cannot work outside their condition.
  if ((move.id === "dreameater" && to.status !== "slp") || (move.id === "snore" && from.status !== "slp") ||
      (own && move.id === "fakeout" && from.activeTurns > 1) || ["counter", "mirrorcoat", "bide", "endeavor"].includes(move.id)) return 0;
  if (!struggle && abilityOf(to, !own) === "wonderguard" && b.dex.getEffectiveness(type, to.species) <= 0) return 0;
  if (move.id === "superfang") return (own ? guess(to, "hp", b.gen) * to.hp / to.maxhp : to.hp) / 2;
  if (move.id === "psywave") return from.level;
  // Variable-power moves list 0 (or a placeholder) as their power.
  let power = hidden ? (own && from.hpPower) || 70 : move.basePower;
  if (move.id === "return") power = own ? Math.max(1, Math.floor(from.happiness * 10 / 25)) : 100;
  if (move.id === "frustration") power = own ? Math.max(1, Math.floor((255 - from.happiness) * 10 / 25)) : 100;
  if (["flail", "reversal"].includes(move.id)) {
    const r = Math.floor(48 * from.hp / from.maxhp);
    power = r < 2 ? 200 : r < 5 ? 150 : r < 10 ? 100 : r < 17 ? 80 : r < 33 ? 40 : 20;
  }
  if (move.id === "magnitude") power = 71;
  if (move.id === "present") power = 40;
  if (move.id === "lowkick" && b.gen > 2) {
    const w = to.species.weightkg;
    power = w < 10 ? 20 : w < 25 ? 40 : w < 50 ? 60 : w < 100 ? 80 : w < 200 ? 100 : 120;
  }
  if (move.id === "facade" && ["brn", "par", "psn", "tox"].includes(from.status)) power *= 2;
  if (["eruption", "waterspout"].includes(move.id)) power = Math.max(1, 150 * from.hp / from.maxhp);
  if (move.multihit) power *= Array.isArray(move.multihit) ? 3 : move.multihit;
  let x = ((2 * from.level / 5 + 2) * power * attack * stage(from.boosts[a] || 0) /
    (defense * stage(to.boosts[d] || 0)) / 50 + 2) * 0.925;
  if (!struggle) {
    if (from.types.includes(type)) x *= 1.5;
    x *= 2 ** b.dex.getEffectiveness(type, to.species);
  }
  if (shield === "thickfat" && ["Fire", "Ice"].includes(type)) x /= 2;
  const power2 = abilityOf(from, own);
  if (phys && ["hugepower", "purepower"].includes(power2)) x *= 2;
  if (own) {
    if (phys && from.item === "choiceband") x *= 1.5;
    if (phys && from.item === "thickclub" && ["Marowak", "Cubone"].includes(from.species.name)) x *= 2;
    if (!phys && from.item === "lightball" && from.species.name === "Pikachu") x *= 2;
    if (BOOSTER[from.item] === type) x *= 1.1;
  }
  if (phys && power2 === "guts" && from.status) x *= 1.5;
  else if (phys && from.status === "brn") x /= 2;
  const PINCH = {overgrow:"Grass", blaze:"Fire", torrent:"Water", swarm:"Bug"};
  if (PINCH[power2] === type && from.hp * 3 <= from.maxhp) x *= 1.5;
  if (phys && shield === "marvelscale" && to.status) x /= 1.5;
  const weather = b.field.weather;
  if (weather === "raindance") x *= type === "Water" ? 1.5 : type === "Fire" ? 0.5 : 1;
  if (weather === "sunnyday") x *= type === "Fire" ? 1.5 : type === "Water" ? 0.5 : 1;
  if (to.side.sideConditions[phys ? "reflect" : "lightscreen"]) x /= 2;
  if (!raw) {
    const m = memory.get(own ? from.side : to.side), foe = own ? to : from, who = foe.side.id + "a: " + foe.name;
    x *= (own ? m?.def : m?.off)?.get(who)?.[phys ? "phys" : "spec"] || 1;
    if (!own && phys && m?.items.get(who) === "choiceband") x *= 1.5;
  }
  return x;
}
function speed(b, p) {
  const a = abilityOf(p, true), w = b.field.weather;
  const quick = (a === "swiftswim" && w === "raindance") || (a === "chlorophyll" && w === "sunnyday");
  return p.getStat("spe", false, true) * (quick ? 2 : 1) * (p.status === "par" ? 0.25 : 1);
}
// A status that fails wastes the turn: types, abilities, Safeguard, a substitute and sleep clause all stop it.
const BLOCKS = {psn:["immunity"], tox:["immunity"], slp:["insomnia","vitalspirit"], par:["limber"], brn:["waterveil"]};
function canStatus(b, move, foe) {
  const s = move.status || "tox";
  if (foe.status || foe.volatiles.substitute || foe.side.sideConditions.safeguard) return false;
  if (!b.dex.getImmunity(s === "tox" ? "psn" : s, foe.species)) return false;
  if (move.id === "thunderwave" && !b.dex.getImmunity("Electric", foe.species)) return false;
  if (BLOCKS[s]?.includes(abilityOf(foe, false))) return false;
  return !(s === "slp" && foe.side.pokemon.some(p => !p.fainted && p.status === "slp"));
}

const STATUS = {brn: "burn", par: "paralysis", slp: "sleep", frz: "freeze", psn: "poison", tox: "badPoison"};
const STATS = {atk: "attack", def: "defense", spa: "specialAttack", spd: "specialDefense", spe: "speed", accuracy: "accuracy", evasion: "evasion"};
const stats = o => { const out = {}; for (const k in STATS) if (o?.[k]) out[STATS[k]] = o[k]; return out; };
const chance = x => x === true ? 1 : x / 100;
// What the game's data does not say in a field of its own.
const HALF = new Set("recover softboiled milkdrink slackoff roost healorder morningsun synthesis moonlight swallow".split(" "));
const SUN = new Set(["morningsun", "synthesis", "moonlight"]);
const OUT = new Set(["whirlwind", "roar"]), CURE = new Set(["healbell", "aromatherapy"]), HOLD = new Set(["meanlook", "block", "spiderweb"]);
const ASLEEP = new Set(["sleeptalk", "snore"]), PINCHED = {counter: "physical", mirrorcoat: "special"};

// The threat a Pokémon poses: its seen moves, and a guess from its types for unseen ones.
function threats(b, m, foe, key, active) {
  const uses = m.seen.get(key) || new Map(), last = active ? m.last : "";
  const known = [...uses.keys()].map(k => b.dex.moves.get(k)).filter(x => x.exists && x.id !== "struggle");
  if (last === "struggle") return [{move: b.dex.moves.get("struggle"), known: true}];
  // Up to three PP Ups may be present; count the plain amount unless it was exceeded.
  const left = known.filter(x => uses.get(x.id) < x.pp || (uses.get(x.id) > x.pp && uses.get(x.id) < x.pp * 1.6));
  const locked = active && m.items.get(key) === "choiceband" && left.find(x => x.id === last);
  if (locked) return [{move: locked, known: true}];
  const types = m.hp.get(key), sure = types && types.length <= 3 ? types : ["???"];
  const out = left.flatMap(x => x.id === "hiddenpower" ? sure.map(type => ({move: {...x, type, basePower: 70, category: "Special"}, known: true})) : [{move: x, known: true}]);
  if (known.length < 4) for (const type of foe.types) if (type !== "???")
    out.push({move: {id: "guess", type, basePower: 80, category: b.gen > 3 && guess(foe, "spa", b.gen) > guess(foe, "atk", b.gen) ? "Special" : "Physical", accuracy: 100, priority: 0, flags: {}}, known: false});
  return out.length ? out : [{move: b.dex.moves.get("struggle"), known: true}];
}
function knockout(b, move, dealt, left, shield) {
  if (dealt <= 0) return 0;
  if (move.damage || move.ohko || ["superfang", "psywave"].includes(move.id)) return +(dealt >= left);
  // Damage rolls run from 85% to 100%, and a critical hit doubles it.
  const over = top => Math.max(0, Math.min(1, (1 - left / top) / 0.15));
  const crit = ["battlearmor", "shellarmor"].includes(shield) ? 0 : move.critRatio > 1 ? (b.gen < 3 ? 0.25 : 0.125) : 0.0625;
  return (1 - crit) * over(dealt / 0.93) + crit * over(2 * dealt / 0.93);
}
// One move's effects, in general terms. `own` says whose move it is; HP is always a share.
function describe(b, move, from, to, own) {
  const foeMax = own ? guess(to, "hp", b.gen) : to.maxhp, left = foeMax * to.hp / to.maxhp, mine = own ? from.maxhp : guess(from, "hp", b.gen);
  const spent = Boolean(move.selfdestruct), dealt = damage(b, from, to, move, own), shield = abilityOf(to, !own), doll = Boolean(to.volatiles?.substitute);
  const attack = move.category !== "Status", curse = move.id === "curse" && !from.types.includes("Ghost"), hits = !attack || dealt > 0;
  const list = attack ? move.secondaries || (move.secondary ? [move.secondary] : []) : [];
  const ill = move.status || (move.id === "toxic" ? "tox" : "") || list.find(x => x.status)?.status || "";
  const confuses = move.volatileStatus === "confusion" || list.some(x => x.volatileStatus === "confusion");
  const inflicts = ill && hits && canStatus(b, {id: move.id, status: ill}, to) ? STATUS[ill] : confuses && !doll && !to.volatiles?.confusion ? "confusion" : "none";
  const extra = list.find(x => x.status || x.boosts || x.self || x.volatileStatus), sun = b.field.weather;
  const self = move.target === "self" || curse, change = curse ? {atk: 1, def: 1, spe: -1} : move.boosts;
  const seeds = move.id === "leechseed" && !to.types.includes("Grass") && !to.volatiles?.leechseed && !doll;
  const twice = (move.flags?.charge && !(move.id === "solarbeam" && sun === "sunnyday")) || false;
  return {
    attack, damage: Math.min(9, dealt / foeMax), knockout: knockout(b, move, dealt, left, shield), accuracy: chance(move.accuracy ?? true), priority: move.priority || 0,
    physical: attack && physical(move, b.gen),
    heal: move.id === "rest" ? 1 : HALF.has(move.id) ? (SUN.has(move.id) && sun ? (sun === "sunnyday" ? 2 / 3 : 0.25) : 0.5) : move.heal ? move.heal[0] / move.heal[1] : move.id === "wish" ? 0.5 :
      move.drain ? Math.min(dealt, left) * move.drain[0] / move.drain[1] / mine : 0,
    healsLater: move.id === "wish", sleepsUser: move.id === "rest",
    cost: spent ? from.hp / from.maxhp : move.recoil ? Math.min(dealt, left) * move.recoil[0] / move.recoil[1] / mine : move.id === "substitute" ? 0.25 : move.id === "bellydrum" ? 0.5 : 0,
    spendsUser: spent, inflicts, inflictChance: inflicts === "none" ? 0 : attack ? (list.find(x => x.status || x.volatileStatus === "confusion")?.chance || 100) / 100 : 1,
    flinch: (list.find(x => x.volatileStatus === "flinch")?.chance || 0) / 100,
    myStats: move.id === "bellydrum" ? {attack: 6} : stats(self ? change : move.self?.boosts || extra?.self?.boosts), foeStats: doll ? {} : stats(self ? null : move.boosts || extra?.boosts),
    statChance: extra && (extra.boosts || extra.self) ? (extra.chance || 100) / 100 : 1,
    wear: seeds ? 0.125 : move.volatileStatus === "partiallytrapped" && hits ? 0.0625 : 0, wearHeals: seeds,
    blocks: Boolean(move.stallingMove) && move.id !== "endure", decoy: move.id === "substitute", forcesOut: OUT.has(move.id) && b.gen > 1, clearsStats: move.id === "haze",
    trapsFoe: HOLD.has(move.id), hazard: move.sideCondition === "spikes" || move.sideCondition === "stealthrock" || move.sideCondition === "toxicspikes", clearsHazard: move.id === "rapidspin",
    curesTeam: CURE.has(move.id), screen: move.sideCondition === "reflect" ? "physical" : move.sideCondition === "lightscreen" ? "special" : "none", weather: move.weather ? 1 : 0,
    stopsRepeats: move.id === "torment" && !to.volatiles?.torment, forcesRepeat: move.id === "encore" && !to.volatiles?.encore, stopsStatusMoves: move.volatileStatus === "taunt",
    returns: PINCHED[move.id] || "none", takesFoeAlong: move.id === "destinybond", onlyAsleep: ASLEEP.has(move.id), sharesHP: move.id === "painsplit",
    waits: twice, rests: Boolean(move.flags?.recharge), failsIfHit: move.id === "focuspunch", works: hits && !(doll && !attack && !self && move.target !== "foeSide" && !OUT.has(move.id)),
  };
}
function body(p, m, key) {
  return {hp: p.hp / p.maxhp, fainted: p.fainted, active: p.isActive, status: STATUS[p.status] || "none", stats: stats(p.boosts), poisonTurns: m.tox.get(key) || 0, sleepTurns: p.status === "slp" ? m.slept.get(key)?.n || 0 : 0,
    selfSleep: Boolean(p.status === "slp" && m.slept.get(key)?.rest), decoy: Boolean(p.volatiles.substitute), seeded: Boolean(p.volatiles.leechseed), confused: Boolean(p.volatiles.confusion),
    mustRest: Boolean(p.volatiles.mustrecharge), noRepeats: Boolean(p.volatiles.torment), repeating: Boolean(p.volatiles.encore), yawning: Boolean(p.volatiles.yawn)};
}
function quickness(b, p, own) {
  return own ? speed(b, p) * stage(p.boosts.spe || 0) : guess(p, "spe", b.gen) * stage(p.boosts.spe || 0) * (p.status === "par" ? 0.25 : 1);
}
// Habits of the opponent, from the public log: how often it leaves, attacks, boosts and heals.
function habits(side, m) {
  const h = m.habits ||= {at: 0, leaves: 0, attacks: 0, boosts: 0, heals: 0, other: 0, dead: true, turnsIn: 0, myTurnsIn: 0}, log = side.battle.log, foe = side.foe.id + "a: ", me = side.id + "a: ";
  for (; h.at < log.length; h.at++) {
    const f = log[h.at].split("|");
    if (f[1] === "turn") { h.turnsIn++; h.myTurnsIn++; }
    if (f[1] === "faint" && f[2].startsWith(foe)) h.dead = true;
    if (f[1] === "switch" || f[1] === "drag") {
      if (f[2].startsWith(foe)) { if (f[1] === "switch" && !h.dead) h.leaves++; h.dead = false; h.turnsIn = 0; }
      if (f[2].startsWith(me)) h.myTurnsIn = 0;
    }
    if (f[1] === "move" && f[2].startsWith(foe) && !f.some(x => x.startsWith("[from]"))) {
      const x = side.battle.dex.moves.get(id(f[3]));
      h[x.category !== "Status" ? "attacks" : x.boosts && x.target === "self" ? "boosts" : x.heal || HALF.has(x.id) || x.id === "rest" ? "heals" : "other"]++;
    }
  }
  return {leaves: h.leaves, attacks: h.attacks, boosts: h.boosts, heals: h.heals, other: h.other, turnsIn: h.turnsIn, myTurnsIn: h.myTurnsIn};
}
function look(side) {
  const req = side.activeRequest, b = side.battle, m = watch(side);
  const foes = side.foe.pokemon, foeKey = p => p.side.id + "a: " + p.name, me = side.active[0], foe = side.foe.active[0], forced = Boolean(req.forceSwitch);
  const menace = foes.map(p => p.fainted ? [] : threats(b, m, p, foeKey(p), p.isActive));
  const kit = side.pokemon.map(p => p.moveSlots.filter(s => s.pp > 0).map(s => b.dex.moves.get(s.id)));
  const worth = x => x.damage * x.accuracy * (x.waits || x.rests ? 0.5 : 1);
  // Every one of ours against every opponent seen: the best hit each way, as a share of full HP.
  const give = side.pokemon.map((p, i) => foes.map(q => p.fainted || q.fainted ? 0 : Math.max(0, ...kit[i].filter(x => x.category !== "Status" && !x.selfdestruct).map(x => worth(describe(b, x, p, q, true))))));
  const take = side.pokemon.map(p => foes.map((q, j) => p.fainted || q.fainted ? 0 : Math.max(0, ...menace[j].map(x => worth(describe(b, x.move, q, p, false))))));
  const faster = side.pokemon.map(p => foes.map(q => { const x = quickness(b, p, true), y = quickness(b, q, false); return x > y * 1.1 ? 1 : x < y * 0.9 ? 0 : 0.5; }));
  const actions = [], command = [], now = req.active?.[0];
  if (!forced) now.moves.forEach((x, k) => {
    if (x.disabled || x.pp === 0) return;
    const move = b.dex.moves.get(x.id);
    actions.push({kind: "move", repeats: m.mine === move.id, uses: x.pp ?? 1, ...describe(b, move, me, foe, true)}); command.push([`move ${k + 1}`, move.id]);
  });
  if (forced || !(now.trapped || now.maybeTrapped || me.trapped)) side.pokemon.forEach((p, i) => {
    if (!p.fainted && !p.isActive) { actions.push({kind: "switch", to: i}); command.push([`switch ${i + 1}`, ""]); }
  });
  const hazards = s => s.sideConditions.spikes?.layers || 0;
  const state = {
    turn: b.turn, forced, active: side.pokemon.indexOf(me), foeActive: Math.max(0, foes.indexOf(foe)),
    mine: side.pokemon.map((p, i) => ({...body(p, m, side.id + "a: " + p.name), canBoost: kit[i].some(x => x.category === "Status" && (x.boosts && x.target === "self" && (x.boosts.atk > 0 || x.boosts.spa > 0) || x.id === "curse" || x.id === "bellydrum")),
      canHeal: kit[i].some(x => HALF.has(x.id) || x.id === "rest"), actsAsleep: kit[i].some(x => ASLEEP.has(x.id))})),
    foes: foes.map(p => body(p, m, foeKey(p))), unseen: side.foe.pokemonLeft - foes.filter(p => !p.fainted).length, give, take, faster,
    foeMoves: foe && !foe.fainted ? menace[foes.indexOf(foe)].map(x => ({kind: "move", known: x.known, repeats: m.last === x.move.id, ...describe(b, x.move, foe, me, false)})) : [],
    myHazards: hazards(side), foeHazards: hazards(side.foe), habits: habits(side, m), actions,
  };
  return {state, command, m};
}
// Turn a general player into one the battle worker can use. Its answer is a place in `actions`.
function general(act) {
  const notes = {};
  return side => {
    const req = side.activeRequest;
    if (!req || req.wait) return null;
    if (req.teamPreview) return "team " + side.pokemon.map((_, i) => i + 1).join("");
    const {state, command, m} = look(side);
    if (!command.length) return "move 1";
    const k = act(state, notes);
    if (!Number.isInteger(k) || !command[k]) throw Error("Answer is not one of the actions: " + String(k).slice(0, 40));
    m.mine = command[k][1];
    return command[k][0];
  };
}
module.exports = {general, look};

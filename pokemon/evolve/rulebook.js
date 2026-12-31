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
  // "[of]" names the holder, except when the holder is the one that is healed.
  const of = f.find(x => x.startsWith("[of] ")), owner = of && f[1] !== "-heal" ? of.slice(5) : f[2];
  const note = (who, kind, name) => { if (who?.startsWith(foe)) m[kind].set(who, id(name)); };
  if (f[1] === "-ability") note(f[2], "abilities", f[3]);
  if (f[1] === "-ability" && f.includes("[from] ability: Trace")) {
    // Both now have the ability that was copied. The copy lasts until its user leaves.
    note(owner, "abilities", f[3]);
    if (f[2].startsWith(foe)) m.traced.add(f[2]);
    return;
  }
  if ((f[1] === "switch" || f[1] === "drag") && f[2].startsWith(foe)) {
    for (const who of m.traced) m.abilities.set(who, "trace");
    m.traced.clear();
  }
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
  if (!m) memory.set(side, m = {at: 0, seen: new Map(), nap: new Map(), items: new Map(), abilities: new Map(), last: "", mine: "", traced: new Set(), wished: new Map(), turn: 0, front: {}});
  // Turns of poison or sleep since each Pokémon came in, and what its Hidden Power could be.
  m.tox ||= new Map(); m.slept ||= new Map(); m.hp ||= new Map();
  // What real hits showed about each opponent: its strength (off) and bulk (def) against our guesses.
  m.off ||= new Map(); m.def ||= new Map(); m.pct ||= new Map(); m.stages ||= new Map(); m.used ||= new Set(); m.noband ||= new Set();
  const log = side.battle.log, foe = side.foe.id + "a: ";
  for (; m.at < log.length; m.at++) {
    const f = log[m.at].split("|");
    announced(m, f, foe);
    if (f[1] === "move" && f[3] === "Wish") m.wished.set(f[2].slice(0, 2), m.turn);
    if (f[1] === "turn") m.turn = +f[2];
    measure(side, m, f);
    if (m.probe) readProbe(side, m, f);
    if (["switch", "drag", "-status", "-curestatus"].includes(f[1])) m.tox.delete(f[2]);
    if (f[1] === "-damage" && f.includes("[from] psn")) m.tox.set(f[2], (m.tox.get(f[2]) || 0) + 1);
    if (f[1] === "-status" && f[3] === "slp") m.slept.set(f[2], {n: 0, rest: f.some(x => x.includes("Rest"))});
    if (f[1] === "cant" && f[3] === "slp" && m.slept.has(f[2])) m.slept.get(f[2]).n++;
    // Count the turns our Rest has used: Sleep Talk fails on the turn the user wakes.
    if (f[2]?.startsWith(side.id + "a: ")) {
      if (f[1] === "-status" && f[3] === "slp") m.nap.set(f[2], f.some(x => x.includes("Rest")) ? 0 : -9);
      if (f[1] === "cant" && f[3] === "slp" && m.nap.has(f[2])) m.nap.set(f[2], m.nap.get(f[2]) + 1);
    }
    if (!f[2]?.startsWith(foe)) continue;
    if (["switch", "drag"].includes(f[1])) m.last = "";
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
// The public HP is out of 100 in some games and out of 48 in others.
const percent = x => { const [now, all] = x.split("/").map(parseFloat); return 100 * now / (all || 100); };
function measure(side, m, f) {
  const b = side.battle, kind = f[1], foeTag = side.foe.id + "a: ", ours = side.id + "a: ";
  const stages = who => { if (!m.stages.has(who)) m.stages.set(who, {atk: 0, def: 0, spa: 0, spd: 0, spe: 0}); return m.stages.get(who); };
  if (kind === "switch" || kind === "drag") {
    const team = f[2].slice(0, 3), before = m.front[team];
    const passed = f.includes("[from] Baton Pass") && m.stages.get(before);
    m.stages.delete(f[2]);
    if (passed) m.stages.set(f[2], {...passed});
    m.front[team] = f[2];
    m.pct.set(f[2], percent(f[4])); m.swing = null;
    if (f[2].startsWith(foeTag)) m.used.clear();
  } else if (kind === "-boost" || kind === "-unboost") {
    const s = stages(f[2]);
    s[f[3]] = Math.max(-6, Math.min(6, (s[f[3]] || 0) + (kind === "-boost" ? 1 : -1) * +f[4]));
  } else if (kind === "-setboost") stages(f[2])[f[3]] = +f[4];
  else if (kind === "-copyboost") m.stages.set(f[2], {...stages(f[3])});
  else if (kind === "-clearnegativeboost") { const s = stages(f[2]); for (const k in s) s[k] = Math.max(0, s[k]); }
  else if (kind === "-clearallboost") m.stages.clear();
  else if (kind === "move") {
    m.swing = {from: f[2], on: f[4], move: id(f[3]), crit: false};
    if (f[2].startsWith(foeTag) && !f.some(x => x.startsWith("[from]"))) {
      m.used.add(id(f[3]));
      // Two different moves without leaving rule a Choice Band out.
      if (m.used.size > 1) { m.noband.add(f[2]); if (m.items.get(f[2]) === "choiceband") m.items.delete(f[2]); }
    }
  } else if (kind === "-crit" && m.swing) m.swing.crit = true;
  else if (kind === "-heal" || kind === "-sethp") m.pct.set(f[2], percent(f[3]));
  else if (kind === "-damage") {
    const before = m.pct.get(f[2]) ?? 100, now = percent(f[3]), s = m.swing;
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
// This ability halves attack and speed for the first five turns. Only our own turns in are known.
const slow = p => !(p.activeTurns > 5);
function guess(p, stat, gen) {
  // Full effort in every stat in the first two generations, an even split (85 each) later.
  const invested = gen <= 2 ? 30 + 63 : 31 + 21;
  const core = Math.floor((2 * p.species.baseStats[stat] + invested) * p.level / 100);
  return stat === "hp" ? core + p.level + 10 : core + 5;
}
function physical(move, gen) {
  return gen <= 3 ? !SPECIAL.includes(move.type) : move.category === "Physical";
}
// The ability of each species that has just one.
const only = new WeakMap();
function abilityOf(b, p, own) {
  // Gen 2 has no abilities: its Gengar and Misdreavus are hit by Ground moves.
  if (b.gen < 3) return "";
  if (own) return p.ability;
  // Kept on the Pokémon: it is asked of every hit, and `p` never outlives what has been told.
  return p.shownAbility ??= publicAbility(p);
}
function publicAbility(p) {
  const told = memory.get(p.side.foe)?.abilities.get(p.side.id + "a: " + p.name);
  if (told) return told;
  if (!only.has(p.species)) {
    const all = [...new Set(Object.values(p.species.abilities).map(id))];
    only.set(p.species, all.length === 1 ? all[0] : "");
  }
  return only.get(p.species);
}
// A matchup with a species never changes, and every hit asks for one. Each game's data has species objects of its own.
const immunities = new WeakMap(), matchups = new WeakMap();
function kept(cache, ask, type, species) {
  let known = cache.get(species);
  if (!known) cache.set(species, known = new Map());
  if (!known.has(type)) known.set(type, ask(type, species));
  return known.get(type);
}
const immune = (b, type, species) => kept(immunities, (x, on) => b.dex.getImmunity(x, on), type, species);
const effect = (b, type, species) => kept(matchups, (x, on) => b.dex.getEffectiveness(x, on), type, species);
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
  if (move.category === "Status" || (!struggle && !immune(b, type, to.species))) return 0;
  const shield = abilityOf(b, to, !own);
  if (!struggle && ((shield === "levitate" && type === "Ground") || (shield === "voltabsorb" && type === "Electric") ||
      (shield === "motordrive" && type === "Electric") ||
      (["waterabsorb", "dryskin"].includes(shield) && type === "Water") || (shield === "flashfire" && type === "Fire"))) return 0;
  // It takes everything if it hits, which its accuracy says. It cannot hit a higher level, or in the first generation a faster one.
  if (move.ohko) return shield === "sturdy" || (b.gen > 1 ? from.level < to.level : quickness(b, from, own) < quickness(b, to, !own)) ? 0 : own ? guess(to, "hp", b.gen) : to.maxhp;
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
  if (!struggle && abilityOf(b, to, !own) === "wonderguard" && effect(b, type, to.species) <= 0) return 0;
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
  if ((move.id === "lowkick" && b.gen > 2) || move.id === "grassknot") {
    const w = to.species.weightkg;
    power = w < 10 ? 20 : w < 25 ? 40 : w < 50 ? 60 : w < 100 ? 80 : w < 200 ? 100 : 120;
  }
  if (move.id === "facade" && ["brn", "par", "psn", "tox"].includes(from.status)) power *= 2;
  if (["eruption", "waterspout"].includes(move.id)) power = Math.max(1, 150 * from.hp / from.maxhp);
  if (move.id === "gyroball") power = Math.min(150, 25 * quickness(b, to, !own) / Math.max(1, quickness(b, from, own)));
  if (move.id === "payback" && quickness(b, from, own) < quickness(b, to, !own)) power *= 2;
  if (move.id === "brine" && to.hp * 2 <= to.maxhp) power *= 2;
  if (move.multihit) power *= Array.isArray(move.multihit) ? 3 : move.multihit;
  let x = ((2 * from.level / 5 + 2) * power * attack * stage(from.boosts[a] || 0) /
    (defense * stage(to.boosts[d] || 0)) / 50 + 2) * 0.925;
  const power2 = abilityOf(b, from, own), match = struggle ? 0 : effect(b, type, to.species);
  if (!struggle && from.types.includes(type)) x *= power2 === "adaptability" ? 2 : 1.5;
  x *= 2 ** match;
  if (match > 0 && ["filter", "solidrock"].includes(shield)) x *= 0.75;
  if (match < 0 && power2 === "tintedlens") x *= 2;
  if (shield === "thickfat" && ["Fire", "Ice"].includes(type)) x /= 2;
  if (type === "Fire" && shield === "heatproof") x /= 2;
  if (type === "Fire" && shield === "dryskin") x *= 1.25;
  if (power2 === "technician" && power <= 60) x *= 1.5;
  if ((power2 === "ironfist" && move.flags?.punch) || (power2 === "reckless" && move.recoil)) x *= 1.2;
  if (phys && power2 === "hustle") x *= 1.5;
  if (phys && power2 === "slowstart" && (!own || slow(from))) x /= 2;
  if (phys && ["hugepower", "purepower"].includes(power2)) x *= 2;
  if (own) {
    if (phys && from.item === "choiceband") x *= 1.5;
    if (!phys && from.item === "choicespecs") x *= 1.5;
    if (from.item === "lifeorb") x *= 1.3;
    if (from.item === "expertbelt" && match > 0) x *= 1.2;
    if (from.item === (phys ? "muscleband" : "wiseglasses")) x *= 1.1;
    if (!phys && from.item === "souldew" && ["Latios", "Latias"].includes(from.species.name)) x *= 1.5;
    // In the second generation the game already counts these two in the stat.
    if (b.gen > 2 && phys && from.item === "thickclub" && ["Marowak", "Cubone"].includes(from.species.name)) x *= 2;
    if (b.gen > (phys ? 3 : 2) && from.item === "lightball" && from.species.name === "Pikachu") x *= 2;
    if (BOOSTER[from.item] === type || b.dex.items.get(from.item).onPlate === type) x *= b.gen > 3 ? 1.2 : 1.1;
  } else if (!phys && to.item === "souldew" && ["Latios", "Latias"].includes(to.species.name)) x /= 1.5;
  if (phys && power2 === "guts" && from.status) x *= 1.5;
  else if (phys && from.status === "brn") x /= 2;
  const PINCH = {overgrow:"Grass", blaze:"Fire", torrent:"Water", swarm:"Bug"};
  if (PINCH[power2] === type && from.hp * 3 <= from.maxhp) x *= 1.5;
  if (phys && shield === "marvelscale" && to.status) x /= 1.5;
  const weather = b.field.effectiveWeather();
  if (b.gen > 3 && !phys && weather === "sandstorm" && to.types.includes("Rock")) x /= 1.5;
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
// Damage as a share of the target's full HP, which for the opponent is our guess of it.
const full = (b, to, own) => own ? guess(to, "hp", b.gen) : to.maxhp;
const share = (dealt, most) => Math.min(9, dealt / most);
// A status that fails wastes the turn: types, abilities, Safeguard and a substitute all stop it.
const BLOCKS = {psn:["immunity"], tox:["immunity"], slp:["insomnia","vitalspirit"], par:["limber"], brn:["waterveil"]};
function canStatus(b, move, foe, own = true) {
  const s = move.status || "tox";
  if (foe.status || foe.volatiles.substitute || foe.side.sideConditions.safeguard) return false;
  if (!immune(b, s === "tox" ? "psn" : s, foe.species)) return false;
  if (move.id === "thunderwave" && !immune(b, "Electric", foe.species)) return false;
  if (BLOCKS[s]?.includes(abilityOf(b, foe, !own))) return false;
  return true;
}

const STATUS = {brn: "burn", par: "paralysis", slp: "sleep", frz: "freeze", psn: "poison", tox: "badPoison"};
const STATS = {atk: "attack", def: "defense", spa: "specialAttack", spd: "specialDefense", spe: "speed", accuracy: "accuracy", evasion: "evasion"};
const stats = o => { const out = {}; for (const k in STATS) if (o?.[k]) out[STATS[k]] = o[k]; return out; };
// What the game's data does not say in a field of its own.
const HALF = new Set("recover softboiled milkdrink slackoff roost healorder morningsun synthesis moonlight swallow".split(" "));
const SUN = new Set(["morningsun", "synthesis", "moonlight"]);
const OUT = new Set(["whirlwind", "roar"]), CURE = new Set(["healbell", "aromatherapy"]), HOLD = new Set(["meanlook", "block", "spiderweb"]);
// Moves that do what no other field can say, in a word. `state.md` explains each.
const ODDLY = Object.fromEntries(Object.entries({randomMove: "metronome assist", foesLastMove: "mirrormove", moveOfPlace: "naturepower", learnsFoesMove: "mimic sketch", becomesFoe: "transform", changesOwnType: "conversion conversion2 camouflage", undoesEvasion: "foresight odorsleuth", bansLastMove: "disable", bansSharedMoves: "imprison", drainsUses: "spite", emptiesKiller: "grudge", stores: "stockpile", usesStored: "spitup", doublesNextElectric: "charge", weakensElectric: "mudsport", weakensFire: "watersport", returnsStatusMoves: "magiccoat", stealsHelp: "snatch", guardsStats: "mist", itemBack: "recycle", copiesAbility: "roleplay", swapsAbilities: "skillswap", charms: "attract", growsWhenRepeated: "furycutter rollout iceball", growsWhenHit: "rage", keepsAwake: "uproar", hurtsIfItMisses: "jumpkick highjumpkick", leavesALittle: "falseswipe", evensHealth: "endeavor", givesBackDouble: "bide", nothing: "splash teleport followme helpinghand"}).flatMap(([word, some]) => some.split(" ").map(x => [x, word])));
// What a berry does by itself, once: a stat goes up or health comes back at a quarter or half of the health, or a status goes.
const BERRY = {salacberry: "speed", liechiberry: "attack", petayaberry: "specialAttack", ganlonberry: "defense", apicotberry: "specialDefense", sitrusberry: "heal", oranberry: "heal", lumberry: "cure", chestoberry: "cure", miracleberry: "cure", mintberry: "cure", goldberry: "heal"};
const TAKES = new Set(["knockoff", "thief", "covet"]), LATER = new Set(["futuresight", "doomdesire"]), SURE = new Set(["lockon", "mindreader"]);
const ASLEEP = new Set(["sleeptalk", "snore"]), RETURNS = {counter: "physical", mirrorcoat: "special"};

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
const HARD = new Set(["clearbody", "whitesmoke"]);
const capped = (p, change) => Object.entries(change).every(([k, n]) => (p.boosts[k] || 0) * Math.sign(n) >= 6);
// Whether a move that is no attack would change nothing if used now.
function idle(b, move, from, to, own, m) {
  const mine = from.side, theirs = to.side, has = (p, x) => Boolean(p.volatiles?.[x]), kind = move.volatileStatus;
  const last = own ? m.last : m.mine;
  if ((HALF.has(move.id) || move.id === "rest") && from.hp >= from.maxhp) return true;
  if (move.boosts && !kind) {
    if (move.target === "self") return capped(from, move.boosts);
    return capped(to, move.boosts) || HARD.has(abilityOf(b, to, !own)) || Boolean(theirs.sideConditions.mist || has(to, "mist"));
  }
  if (move.weather) return b.field.weather === id(move.weather) && (b.gen > 2 || id(move.weather) === "sandstorm");
  if (move.sideCondition) {
    const up = (move.target === "foeSide" ? theirs : mine).sideConditions[id(move.sideCondition)];
    const most = {spikes: b.gen < 3 ? 1 : 3, toxicspikes: 2}[id(move.sideCondition)] || 1;
    return Boolean(up) && !move.stallingMove && up.layers >= most;
  }
  switch (move.id) {
    case "rest": return from.status === "slp" || ["insomnia", "vitalspirit"].includes(abilityOf(b, from, own));
    case "substitute": return has(from, "substitute") || from.hp * 4 <= from.maxhp;
    case "bellydrum": return from.hp * 2 <= from.maxhp || from.boosts.atk >= 6;
    case "curse": return from.types.includes("Ghost") ? has(to, "curse") : capped(from, {atk: 1, def: 1});
    case "nightmare": return to.status !== "slp" || has(to, "nightmare");
    case "yawn": return has(to, "yawn") || !canStatus(b, {id: move.id, status: "slp"}, to, own);
    case "refresh": return !["brn", "par", "psn", "tox"].includes(from.status);
    case "healbell": case "aromatherapy": return mine.pokemon.every(p => p.fainted || !p.status);
    case "sleeptalk": case "snore": return from.status !== "slp";
    case "wish": return b.turn - (m.wished.get(mine.id) ?? -9) < 2;
    case "batonpass": case "healingwish": case "lunardance": return mine.pokemonLeft <= 1;
    case "whirlwind": case "roar": return b.gen < 2 || theirs.pokemonLeft <= 1 || has(to, "ingrain") || abilityOf(b, to, !own) === "suctioncups";
    case "encore": case "disable": return !last || has(to, move.id);
    case "leechseed": return to.types.includes("Grass") || has(to, "leechseed");
    case "attract": return has(to, "attract") || !from.gender || !to.gender || [from.gender, to.gender].includes("N") || from.gender === to.gender || abilityOf(b, to, !own) === "oblivious";
  }
  if (kind && !move.stallingMove && !["destinybond", "charge"].includes(kind)) return has(move.target === "self" ? from : to, kind) && !move.boosts;
  return false;
}
// The chance to hit, with accuracy and evasion stages, weather and abilities.
function aim(b, move, from, to, own) {
  if (move.accuracy === true || move.accuracy === undefined) return 1;
  const a = abilityOf(b, from, own), z = abilityOf(b, to, !own), w = b.field.effectiveWeather();
  if (a === "noguard" || z === "noguard") return 1;
  if (move.ohko) return 0.3;
  let base = move.accuracy;
  if (move.id === "thunder" && b.gen > 1 && w === "raindance") return 1;
  if (move.id === "thunder" && b.gen > 1 && w === "sunnyday") base = 50;
  if (move.id === "blizzard" && b.gen > 3 && w === "hail") return 1;
  const n = Math.max(-6, Math.min(6, (from.boosts?.accuracy || 0) - (to.boosts?.evasion || 0)));
  base *= n >= 0 ? (3 + n) / 3 : 3 / (3 - n);
  if (a === "compoundeyes") base *= 1.3;
  if (a === "hustle" && move.category !== "Status" && physical(move, b.gen)) base *= 0.8;
  if ((z === "sandveil" && w === "sandstorm") || (z === "snowcloak" && w === "hail")) base *= 0.8;
  return Math.min(1, base / 100);
}
// Whether a move takes a turn before it hits.
const charges = (b, move) => Boolean(move.flags?.charge && !(move.id === "solarbeam" && b.field.effectiveWeather() === "sunnyday"));
// One move's effects, in general terms. `own` says whose move it is; HP is always a share.
function describe(b, move, from, to, own, m) {
  const foeMax = full(b, to, own), left = foeMax * to.hp / to.maxhp, mine = own ? from.maxhp : guess(from, "hp", b.gen);
  const spent = Boolean(move.selfdestruct), dealt = damage(b, from, to, move, own), shield = abilityOf(b, to, !own), doll = Boolean(to.volatiles?.substitute);
  const attack = move.category !== "Status", curse = move.id === "curse" && !from.types.includes("Ghost"), haunts = move.id === "curse" && !curse, returns = RETURNS[move.id] || "none";
  // A move that returns the damage it takes has no damage of its own to predict.
  const hits = !attack || dealt > 0 || (returns !== "none" && immune(b, move.type, to.species));
  const list = attack ? move.secondaries || (move.secondary ? [move.secondary] : []) : [];
  const ill = move.status || (move.id === "toxic" ? "tox" : "") || list.find(x => x.status)?.status || "";
  const confuses = move.volatileStatus === "confusion" || list.some(x => x.volatileStatus === "confusion");
  const inflicts = ill && hits && canStatus(b, {id: move.id, status: ill}, to, own) ? STATUS[ill] : confuses && !doll && shield !== "owntempo" && !to.volatiles?.confusion ? "confusion" : "none";
  const extra = list.find(x => x.status || x.boosts || x.self || x.volatileStatus), sun = b.field.effectiveWeather();
  const self = move.target === "self" || curse, change = curse ? {atk: 1, def: 1, spe: -1} : move.boosts;
  const seeds = move.id === "leechseed" && !to.types.includes("Grass") && !to.volatiles?.leechseed && !doll;
  const told = {
    type: move.id === "hiddenpower" && own ? from.hpType || move.type : move.type, power: (move.basePower || 0) / 100, attack, damage: share(dealt, foeMax), knockout: doll ? 0 : knockout(b, move, dealt, left, shield), accuracy: aim(b, move, from, to, own), priority: move.priority || 0,
    // Up to the third generation the type decides, and this move has the type of its user.
    physical: attack && physical(move.id === "hiddenpower" && own && from.hpType ? {type: from.hpType, category: move.category} : move, b.gen),
    heal: move.id === "rest" ? 1 : HALF.has(move.id) ? (SUN.has(move.id) && sun ? (sun === "sunnyday" ? 2 / 3 : 0.25) : 0.5) : move.heal ? move.heal[0] / move.heal[1] : move.id === "wish" ? 0.5 :
      move.drain ? Math.min(dealt, left) * move.drain[0] / move.drain[1] / mine : 0,
    healsLater: move.id === "wish", sleepsUser: move.id === "rest",
    cost: spent ? from.hp / from.maxhp : move.recoil ? Math.min(dealt, left) * move.recoil[0] / move.recoil[1] / mine : move.id === "substitute" ? 0.25 : move.id === "bellydrum" || haunts ? 0.5 : 0,
    spendsUser: spent, inflicts, inflictChance: inflicts === "none" ? 0 : attack ? (list.find(x => x.status || x.volatileStatus === "confusion")?.chance || 100) / 100 : 1,
    flinch: (list.find(x => x.volatileStatus === "flinch")?.chance || 0) / 100,
    myStats: move.id === "bellydrum" ? {attack: 6} : stats(self ? change : move.self?.boosts || extra?.self?.boosts), foeStats: doll ? {} : stats(self ? null : move.boosts || extra?.boosts),
    statChance: extra && (extra.boosts || extra.self) ? (extra.chance || 100) / 100 : 1,
    wear: haunts || move.id === "nightmare" ? 0.25 : seeds ? 0.125 : move.volatileStatus === "partiallytrapped" && hits ? 0.0625 : 0, wearHeals: seeds,
    blocks: Boolean(move.stallingMove) && move.id !== "endure", decoy: move.id === "substitute", forcesOut: OUT.has(move.id) && b.gen > 1, clearsStats: move.id === "haze",
    trapsFoe: HOLD.has(move.id), hazard: move.sideCondition === "spikes" || move.sideCondition === "stealthrock" || move.sideCondition === "toxicspikes", clearsHazard: move.id === "rapidspin",
    curesTeam: CURE.has(move.id), screen: move.sideCondition === "reflect" ? "physical" : move.sideCondition === "lightscreen" ? "special" : "none", weather: move.weather ? 1 : 0,
    stopsRepeats: move.id === "torment" && !to.volatiles?.torment, forcesRepeat: move.id === "encore" && !to.volatiles?.encore, stopsStatusMoves: move.volatileStatus === "taunt",
    returns, takesFoeAlong: move.id === "destinybond", onlyAsleep: ASLEEP.has(move.id), sharesHP: move.id === "painsplit",
    passesStats: move.id === "batonpass", curesSelf: move.id === "refresh", sleepsLater: move.id === "yawn", endsBoth: move.id === "perishsong", guardsTeam: move.sideCondition === "safeguard",
    waits: charges(b, move), rests: Boolean(move.flags?.recharge), failsIfHit: move.id === "focuspunch", works: hits && ODDLY[move.id] !== "nothing" && !(doll && !attack && !self && !["foeSide", "allySide", "allyTeam", "all"].includes(move.target) && !OUT.has(move.id)) &&
      (attack ? move.id !== "snore" || from.status === "slp" : !idle(b, move, from, to, own, m) && !((ill || confuses) && inflicts === "none" && !move.boosts)),
    locks: Boolean(own && /^choice/.test(from.item)), goesOn: move.self?.volatileStatus === "lockedmove", endures: move.id === "endure", takesItem: TAKES.has(move.id), swapsItems: move.id === "trick",
    hitsLater: LATER.has(move.id), catchesLeaver: move.id === "pursuit", breaksScreens: move.id === "brickbreak", copiesStats: move.id === "psychup", moreCrits: move.id === "focusenergy" || (move.critRatio || 1) > 1,
    sureNext: SURE.has(move.id), regainsLater: move.id === "ingrain", special: ODDLY[move.id] || "none",
  };
  // Better to say that nothing is known of a move than to let it look like one that does nothing.
  if (told.special === "none" && !attack && !Object.entries(told).some(([k, v]) => !["special", "type", "power", "accuracy", "priority", "statChance", "works", "locks", "inflictChance"].includes(k) && (typeof v === "object" ? Object.keys(v).length : v && v !== "none")) && !ill && !confuses && !move.boosts) told.special = "unknown";
  return told;
}
// HP lost and regained at the end of each turn in front.
function wears(b, p, m, key, own) {
  const old = b.gen < 2, w = b.field.effectiveWeather(), v = p.volatiles;
  const able = abilityOf(b, p, own);
  if (able === "magicguard") return 0;
  let x = able === "poisonheal" && ["psn", "tox"].includes(p.status) ? -1 / 8 : p.status === "brn" || p.status === "psn" ? (old ? 1 / 16 : 1 / 8) : p.status === "tox" ? ((m.tox.get(key) || 0) + 1) / 16 : 0;
  if (v.leechseed) x += old ? 1 / 16 : 1 / 8;
  if (v.curse || (v.nightmare && p.status === "slp")) x += 1 / 4;
  if (v.partiallytrapped && !old) x += 1 / 16;
  if (w === "sandstorm" && !p.types.some(y => ["Rock", "Ground", "Steel"].includes(y))) x += b.gen < 3 ? 1 / 8 : 1 / 16;
  if (w === "hail" && !p.types.includes("Ice")) x += 1 / 16;
  return x;
}
// Whether `q` could not leave while `p` is in front, by the ability of `p`.
function holds(b, p, q, own) {
  const able = q && !q.fainted ? abilityOf(b, p, own) : "";
  return able === "shadowtag" || able === "magnetpull" && q.types.includes("Steel") || able === "arenatrap" && !q.types.includes("Flying") && abilityOf(b, q, !own) !== "levitate";
}
function body(b, p, m, key, own, facing) {
  const item = own ? p.item : m.items.get(key);
  // What everybody can look up about a Pokémon that they see. Its own numbers stay hidden.
  const base = p.species.baseStats, looked = {types: p.types.slice(), base: Object.fromEntries(Object.entries({hp: "hp", ...STATS}).filter(([k]) => k in base).map(([k, name]) => [name, base[k] / 100]))};
  return {...looked, wear: wears(b, p, m, key, own), regains: (item === "leftovers" ? 1 / 16 : 0) + (p.volatiles.ingrain ? 1 / 16 : 0), hp: p.hp / p.maxhp, fainted: p.fainted, active: p.isActive, status: STATUS[p.status] || "none", stats: stats(p.boosts), poisonTurns: m.tox.get(key) || 0, sleepTurns: p.status === "slp" ? m.slept.get(key)?.n || 0 : 0,
    selfSleep: Boolean(p.status === "slp" && m.slept.get(key)?.rest), decoy: Boolean(p.volatiles.substitute), seeded: Boolean(p.volatiles.leechseed), confused: Boolean(p.volatiles.confusion),
    mustRest: Boolean(p.volatiles.mustrecharge), noRepeats: Boolean(p.volatiles.torment), repeating: Boolean(p.volatiles.encore), yawning: Boolean(p.volatiles.yawn), holds: holds(b, p, facing, own), curesOnLeaving: abilityOf(b, p, own) === "naturalcure", scares: abilityOf(b, p, own) === "intimidate"};
}
function quickness(b, p, own) {
  // Our own number from the game has the stages in it, and the paralysis too in the first two generations.
  let x = own ? p.getStat("spe", false, true) : guess(p, "spe", b.gen) * stage(p.boosts.spe || 0);
  const a = abilityOf(b, p, own), w = b.field.effectiveWeather();
  if (a === "slowstart" && (!own || slow(p))) x /= 2;
  if ((a === "swiftswim" && w === "raindance") || (a === "chlorophyll" && w === "sunnyday")) x *= 2;
  if (own && p.item === "choicescarf") x *= 1.5;
  if (p.status && a === "quickfeet") return x * 1.5;
  return p.status === "par" && (!own || b.gen > 2) ? x / 4 : x;
}
const NOTHING = new Set(["-fail", "-miss", "-immune", "-notarget", "-nothing", "-block"]);
// Habits of the opponent, from the public log: how often it leaves, attacks, boosts and heals. Also notes our latest
// move since coming in (`used`), and whether any line under it shows that it did something (`did`) or not (`said`).
function habits(side, m) {
  const h = m.habits ||= {at: 0, leaves: 0, attacks: 0, boosts: 0, heals: 0, other: 0, dead: true, turnsIn: 0, myTurnsIn: 0, used: "", open: false, said: false, did: false}, log = side.battle.log, foe = side.foe.id + "a: ", me = side.id + "a: ";
  for (; h.at < log.length; h.at++) {
    const f = log[h.at].split("|"), ours = Boolean(f[2]?.startsWith(me)), muddled = f[1] === "-activate" && f[3] === "confusion";
    // A move called by another (Sleep Talk) is part of that use.
    if (f[1] === "move" && !(ours && f.some(x => x.startsWith("[from]") && !x.includes("lockedmove")))) {
      h.open = ours;
      if (ours) Object.assign(h, {used: id(f[3]), said: false, did: false});
    } else if (["", "turn", "upkeep", "cant"].includes(f[1]) || muddled) h.open = false;
    else if (h.open && f[1]?.[0] === "-" && f[1] !== "-hint" && f[1] !== "-message") {
      if (NOTHING.has(f[1]) || /boost$/.test(f[1]) && f[4] === "0" || f[1] === "-activate" && /(Protect|Detect)$/.test(f[3])) h.said = true;
      // Burn and Leftovers ticks, and the opponent waking up or snapping out before its turn, are not the move's doing.
      else if (!(/^-(damage|heal)$/.test(f[1]) && f.some(x => x.startsWith("[from]")) || !ours && (f[1] === "-curestatus" && f.includes("[msg]") || f[3] === "confusion" && f[1] === "-end"))) h.did = true;
    }
    if (ours && (["cant", "faint", "switch", "drag"].includes(f[1]) || muddled)) h.used = "";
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
// The battle stands still while it is looked at, so each value of a Pokémon is read through the guard once. A value
// that may not be read is still refused when it is asked for.
class Still {
  constructor(real) { this.real = real; this.read = {}; this.plain = {}; this.boosted = {}; }
  // Every caller asks for the stat without items and abilities, so only the stages tell two answers apart.
  getStat(stat, unboosted, unmodified) { return (unboosted ? this.plain : this.boosted)[stat] ??= this.real.getStat(stat, unboosted, unmodified); }
}
for (const k of "species side name level types status hp maxhp boosts volatiles fainted isActive gender item ability happiness hpType hpPower activeTurns moveSlots trapped".split(" "))
  Object.defineProperty(Still.prototype, k, {get() { const x = this.read[k]; return x === undefined ? this.read[k] = this.real[k] : x; }});
function look(side) {
  // The battle stands still meanwhile, so what is asked of it for every move is asked once.
  const req = side.activeRequest, {gen, turn, dex, field} = side.battle, sky = field.effectiveWeather(), m = watch(side);
  const b = {gen, turn, dex, field: {weather: field.weather, effectiveWeather: () => sky}};
  // Places stay the same all battle: ours in the order of the first turn, theirs as they appeared.
  const team = m.team ||= side.pokemon, foes = m.met ||= [];
  for (const p of side.foe.pokemon) if (!foes.includes(p)) foes.push(p);
  const read = new Map(), still = p => p && (read.get(p) || read.set(p, new Still(p)).get(p));
  const ours = team.map(still), theirs = foes.map(still), me = still(side.active[0]), foe = still(side.foe.active[0]);
  const foeKey = p => p.side.id + "a: " + p.name, forced = Boolean(req.forceSwitch);
  const menace = theirs.map(p => p.fainted ? [] : threats(b, m, p, foeKey(p), p.isActive));
  const kit = ours.map(p => p.moveSlots.filter(s => s.pp > 0).map(s => b.dex.moves.get(s.id)));
  // What a move is worth: damage times the chance to hit, half if it takes two turns. The rest of its description is not needed here.
  const worth = (x, dealt, p, q, own) => dealt * aim(b, x, p, q, own) * (charges(b, x) || x.flags?.recharge ? 0.5 : 1);
  const hit = (x, p, q, own) => share(damage(b, p, q, x, own), full(b, q, own));
  // Every one of ours against every opponent seen: the best hit each way, as a share of full HP.
  // What the one in front does to each of them is kept, as `against` asks for the same numbers again.
  const front = theirs.map(() => new Map());
  const blow = (x, p, q, j) => { const dealt = hit(x, p, q, true); if (p === me) front[j].set(x, dealt); return worth(x, dealt, p, q, true); };
  const give = ours.map((p, i) => theirs.map((q, j) => p.fainted || q.fainted ? 0 : Math.max(0, ...kit[i].filter(x => x.category !== "Status" && !x.selfdestruct).map(x => blow(x, p, q, j)))));
  const take = ours.map(p => theirs.map((q, j) => p.fainted || q.fainted ? 0 : Math.max(0, ...menace[j].map(x => worth(x.move, hit(x.move, q, p, false), q, p, false)))));
  const faster = ours.map(p => theirs.map(q => { const x = quickness(b, p, true), y = quickness(b, q, false); return x > y * 1.1 ? 1 : x < y * 0.9 ? 0 : 0.5; }));
  const actions = [], command = [], now = req.active?.[0], seen = habits(side, m), h = m.habits;
  // The first two generations show some failures, such as Roar, by no line at all.
  const failed = !h.did && (h.said || b.gen < 3);
  if (!forced) now.moves.forEach((x, k) => {
    if (x.disabled || x.pp === 0) return;
    const move = b.dex.moves.get(x.id);
    // The same move on each opponent seen, were it in front now, for the one that may come in.
    const against = theirs.map((q, j) => q.fainted ? 0 : front[j].get(move) ?? share(damage(b, me, q, move, true), full(b, q, true)));
    actions.push({kind: "move", repeats: m.mine === move.id, lastUsed: h.used === move.id, lastFailed: h.used === move.id && failed, uses: x.pp ?? 1, ...describe(b, move, me, foe, true, m), against}); command.push([`move ${k + 1}`, move.id]);
  });
  if (forced || !(now.trapped || now.maybeTrapped || me.trapped)) ours.forEach((p, i) => {
    if (!p.fainted && !p.isActive) { actions.push({kind: "switch", to: i}); command.push([`switch ${side.pokemon.indexOf(p.real) + 1}`, ""]); }
  });
  const hazards = s => ["spikes", "stealthrock", "toxicspikes"].reduce((n, x) => n + (s.sideConditions[x]?.layers || 0), 0);
  const screens = s => ({physical: Boolean(s.sideConditions.reflect), special: Boolean(s.sideConditions.lightscreen), status: Boolean(s.sideConditions.safeguard)});
  const state = {
    turn: b.turn, forced, active: ours.indexOf(me), foeActive: Math.max(0, theirs.indexOf(foe)),
    mine: ours.map((p, i) => ({...body(b, p, m, side.id + "a: " + p.name, true, foe), eats: BERRY[p.item] || "none", canBoost: kit[i].some(x => x.category === "Status" && (x.boosts && x.target === "self" && (x.boosts.atk > 0 || x.boosts.spa > 0) || x.id === "curse" || x.id === "bellydrum")),
      canHeal: kit[i].some(x => HALF.has(x.id) || x.id === "rest"), actsAsleep: kit[i].some(x => ASLEEP.has(x.id))})),
    foes: theirs.map(p => body(b, p, m, foeKey(p), false, me)), unseen: side.foe.pokemonLeft - theirs.filter(p => !p.fainted).length, give, take, faster,
    foeMoves: foe && !foe.fainted ? menace[theirs.indexOf(foe)].map(x => ({kind: "move", known: x.known, repeats: m.last === x.move.id, ...describe(b, x.move, foe, me, false, m)})) : [],
    myHazards: hazards(side), foeHazards: hazards(side.foe), myScreens: screens(side), foeScreens: screens(side.foe), habits: seen, luck: side.luck, actions,
  };
  return {state, command, m};
}
// Turn a general player into one the battle worker can use. Its answer is a place in `actions`.
function general(act, notes = {}) {
  let last = [];
  const choose = side => {
    const req = side.activeRequest;
    if (!req || req.wait) return null;
    if (req.teamPreview) return "team " + side.pokemon.map((_, i) => i + 1).join("");
    const {state, command, m} = look(side);
    last = command;
    if (!command.length) return "move 1";
    const k = act(state, notes);
    if (!Number.isInteger(k) || !command[k]) throw Error("Answer is not one of the actions: " + String(k).slice(0, 40));
    m.mine = command[k][1];
    return command[k][0];
  };
  // For looking ahead: the commands there were at the last choice, and the same player in a copy of the battle in which
  // it gave the command `option`.
  const move = option => last.find(x => x[0] === option)?.[1] || "";
  return Object.assign(choose, {options: () => last.map(x => x[0]), took: (side, option) => { memory.get(side).mine = move(option); },
    fork: (act, from, to, option) => { carry(from, to); memory.get(to).mine = move(option); return general(act, structuredClone(notes)); }});
}
// Give `to`, the same side in a copy of the battle, everything noted about `from`.
function carry(from, to) {
  const {team, met, ...rest} = memory.get(from), m = structuredClone(rest), here = [from.pokemon, from.foe.pokemon], there = [to.pokemon, to.foe.pokemon];
  m.team = team.map(p => there[0][here[0].indexOf(p)]);
  m.met = met.map(p => there[1][here[1].indexOf(p)]);
  m.at = m.habits.at = to.battle.log.length;
  memory.set(to, m);
}
const recall = side => memory.get(side);
module.exports = {general, look, recall};

"use strict";
// Plays tournament battles under any game's rules. Reads one JSON request per line.
const readline = require("node:readline");
const {Battle, Dex, TeamValidator, Teams} = require(process.argv[2]);
// Set ENGINE_EVENTS=1 to use the engine's own event lookup, which gives the same battles more slowly.
if (!process.env.ENGINE_EVENTS) require("./fast_events").install(require(process.argv[2]));
const script = require("./emerald_script");
const tables = process.argv[3] ? script.load(process.argv[3]) : null;
const PLAYERS = {
  tower: q => {
    const rng = stream(q.aiSeed >>> 0);
    return side => script.choose(tables, side, rng, {remember: true});
  },
  random: q => {
    const rng = stream(q.aiSeed >>> 0);
    return side => { const all = require("./search_player").commands(side); return all.length ? all[Math.floor(rng() * all.length)] : null; };
  },
  plan: () => require("./plan_player").choose,
  search: q => require("./search_player").player(Battle, {pool: pool(q), seed: q.aiSeed ^ 0x5bd1e995, samples: q.samples || 8, ...q.tune}),
  // The same look-ahead, but a trained critic judges the position after a few turns.
  critic: q => require("./search_player").player(Battle, {pool: pool(q), seed: q.aiSeed ^ 0x5bd1e995, samples: q.samples || 8,
    depth: q.depth || 4, judge: require("./critic").judge(require("./critic.json"))}),
  // The same few turns with the old score, to separate the critic from the shorter trial.
  short: q => require("./search_player").player(Battle, {pool: pool(q), seed: q.aiSeed ^ 0x5bd1e995, samples: q.samples || 8, depth: 4}),
  estimate: () => require("./generation_policy").choose,
  // Kakuna draws from its own probabilities, as its authors run it. "kakuna-top" takes the likeliest.
  kakuna: q => require("./outside_player").player({seed: q.aiSeed}),
  "kakuna-top": q => require("./outside_player").player({seed: q.aiSeed, sample: false}),
  gen3: () => side => require("./emerald_player").choose(side, {remember: true, dynamicMoves: true, buildAware: true}),
};
// "plan~20" is the plan player with 20% of its commands replaced by a random legal one.
function controller(name, q) {
  if (typeof name !== "string") throw Error("Expected player name");
  if (name.startsWith("local:") && q.localPlayers && Object.hasOwn(q.localPlayers, name))
    return require(q.localPlayers[name]).create({seed: q.aiSeed, rules: q.rules});
  const [base, slips, extra] = name.split("~");
  if (!Object.hasOwn(PLAYERS, base) || extra !== undefined || (slips !== undefined && (!/^\d+$/.test(slips) || Number(slips) > 100))) throw Error("Unknown player " + name);
  const choose = PLAYERS[base](q);
  if (!slips) return choose;
  const draw = stream((q.aiSeed ^ 0x2545f491) >>> 0), {commands} = require("./search_player");
  return side => {
    const usual = choose(side);
    if (!usual || draw() * 100 >= Number(slips)) return usual;
    const all = commands(side);
    return all[Math.floor(draw() * all.length)];
  };
}
const id = x => String(x).toLowerCase().replace(/[^a-z0-9]/g, "");
const names = {hijumpkick: "highjumpkick", faintattack: "feintattack", smellingsalt: "smellingsalts", vicegrip: "visegrip",
};
const stream = seed => () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
const format = rules => ({...Dex.formats.get("gen" + Dex.mod(rules).gen + "customgame"), mod: rules});

// Cartridge opponents carry plain PP. An entrant may have used PP Ups.
class Match extends Battle {
  start() {
    for (const side of this.sides) for (const p of side.pokemon) if (p.set.plainPP) {
      p.ppUps.fill(0);
      for (const slot of p.baseMoveSlots) slot.pp = slot.maxpp = this.dex.moves.get(slot.id).pp;
      p.moveSlots = p.baseMoveSlots.slice();
    }
    super.start();
  }
}
function complete(rules, mon) {
  const dex = Dex.mod(rules), s = dex.species.get(mon.species);
  const form = mon.form ? dex.species.get([s.name, ...(s.otherFormes || [])][mon.form]) : s;
  const moves = mon.moves.map(x => dex.moves.get(names[id(x)] || x));
  if (!s.exists || s.gen > dex.gen || moves.some(x => !x.exists || x.gen > dex.gen) || (mon.item && !dex.items.get(mon.item).exists))
    throw Error("Unknown set " + JSON.stringify(mon));
  const abilities = Object.entries(form.abilities).filter(([k]) => k !== "H").map(x => x[1]);
  return {...mon, species: form.exists ? form.name : s.name, name: "", moves: moves.map(x => x.name),
    ability: mon.ability || (dex.gen < 3 ? "No Ability" : abilities[(mon.slot || 0) % abilities.length]), plainPP: true};
}
function generated(q) {
  // Three members of a simulator random-battle team, with the climb's level.
  const {gen} = Dex.mod(q.rules);
  for (let k = 0; ; k++) {
    const seed = q.seed.map((x, i) => (x + (i ? 0 : k)) & 65535);
    const team = Teams.getGenerator("gen" + gen + "randombattle", seed).getTeam().filter(m => !q.banned.includes(Dex.species.get(m.species).baseSpecies)).slice(0, 3);
    if (team.length === 3) return team.map(m => ({...m, name: "", level: q.level, plainPP: true, nature: m.nature || "Serious"}));
  }
}
const pools = new Map();
function pool(q) {
  // Sets an entrant may expect: the published tables of a native challenge, or 1,200 sets
  // from the public generator. It is fixed before the run and never holds the actual draw.
  const key = q.rules + (q.poolName || "generated");
  if (!pools.has(key)) pools.set(key, q.pool ? q.pool.map(m => complete(q.rules, m)) : Array.from({length: 400}, (_, i) =>
    generated({rules: q.rules, banned: q.banned || [], seed: [77, 5, i, 1], level: 50})).flat());
  return pools.get(key);
}
function legal(q) {
  // Teams may trade within the generation. Game-specific mods still govern battles.
  const {gen} = Dex.mod(q.rules);
  const v = new TeamValidator({...Dex.formats.get(`gen${gen}customgame`), name: "Entry", ruleset: ["Obtainable", "Max Level = 100"]});
  return v.validateTeam(structuredClone(q.team)) || [];
}
function prepare(q) {
  if (!["gen1", "gen2", "gen3", "gen3rs", "gen4pt"].includes(q.rules)) throw Error("Unsupported battle rules");
  const dex = Dex.mod(q.rules), text = typeof q.team === "string";
  const size = q.size ?? 3, level = q.level ?? 50;
  if (!Number.isInteger(size) || size < 1 || size > 6 || !Number.isInteger(level) || level < 1 || level > 100) throw Error("Invalid party size or level");
  let incoming;
  if (text) {
    if (q.team.trim().startsWith("[")) throw Error("Use an array for JSON teams");
    const blocks = q.team.trim().split(/\n\s*\n|\n---\s*\n/).filter(x => x.trim()).map(x => x.split("\n").map(s => s.trim()).join("\n"));
    const allowed = /^(?:Ability:|Level:|EVs:|IVs:|Shiny:|Happiness:|Gender:|[A-Za-z]+ Nature$|[-~] )/;
    for (const block of blocks) {
      const lines = block.trim().split("\n").map(x => x.trim());
      if (lines.slice(1).some(line => !allowed.test(line))) throw Error("Unknown team export field");
    }
    incoming = Teams.import(blocks.map(x => /^Level:/m.test(x) ? x : x + "\nLevel: " + level).join("\n\n"));
  } else incoming = structuredClone(q.team);
  if (!Array.isArray(incoming) || incoming.length !== size) throw Error("Use exactly " + size + " Pokemon");
  const keys = new Set(["name", "species", "item", "ability", "nature", "gender", "level", "moves", "ivs", "evs", "happiness", "shiny", "plainPP", "speciesId", "role"]);
  const stats = ["hp", "atk", "def", "spa", "spd", "spe"];
  const species = new Set(), items = new Set();
  if (q.banned !== undefined && (!Array.isArray(q.banned) || q.banned.some(x => typeof x !== "string"))) throw Error("Expected banned species list");
  if (q.uniqueItems !== undefined && typeof q.uniqueItems !== "boolean") throw Error("Expected uniqueItems boolean");
  const banned = new Set((q.banned || []).map(x => id(dex.species.get(x).baseSpecies)));
  const team = incoming.map(mon => {
    if (!mon || typeof mon !== "object" || Array.isArray(mon) || Object.keys(mon).some(k => !keys.has(k))) throw Error("Unknown Pokemon set field");
    for (const key of ["speciesId", "role"]) delete mon[key];
    if (mon.gender === false) mon.gender = "";
    if (typeof mon.species !== "string" || mon.level !== level) throw Error("Use a named species at level " + level);
    for (const k of ["name", "item", "ability", "nature", "gender"]) if (mon[k] !== undefined && typeof mon[k] !== "string") throw Error("Expected text in " + k);
    if (mon.plainPP !== undefined && mon.plainPP !== true) throw Error("This match uses ordinary PP");
    if (mon.shiny !== undefined && typeof mon.shiny !== "boolean") throw Error("Expected shiny boolean");
    if (mon.happiness !== undefined && (!Number.isInteger(mon.happiness) || mon.happiness < 0 || mon.happiness > 255)) throw Error("Happiness must be 0 to 255");
    for (const [key, max] of [["ivs", 31], ["evs", 255]]) {
      const values = mon[key];
      if (!values || typeof values !== "object" || Object.keys(values).length !== 6 || stats.some(k => !Number.isInteger(values[k]) || values[k] < 0 || values[k] > max)) throw Error("Supply all six " + key);
    }
    if (dex.gen > 2 && Object.values(mon.evs).reduce((a, x) => a + x, 0) > 510) throw Error("EV total exceeds 510");
    if (!Array.isArray(mon.moves) || mon.moves.length < 1 || mon.moves.length > 4 || mon.moves.some(x => typeof x !== "string")) throw Error("Use one to four moves");
    const s = dex.species.get(mon.species), item = dex.items.get(mon.item || "");
    const ability = dex.abilities.get(mon.ability || (dex.gen < 3 ? "No Ability" : s.abilities[0]));
    const nature = dex.natures.get(mon.nature || "Serious");
    const moves = mon.moves.map(x => dex.moves.get(names[id(x)] || x));
    if (!s.exists || s.gen > dex.gen || (mon.item && (!item.exists || item.gen > dex.gen)) || !ability.exists || !nature.exists || moves.some(m => !m.exists || m.gen > dex.gen)) throw Error("Unknown or unavailable set " + mon.species);
    const base = id(s.baseSpecies);
    if (species.has(base) || banned.has(base)) throw Error("Repeated or banned species " + s.name);
    if (q.uniqueItems && item.id && items.has(item.id)) throw Error("Repeated item " + item.name);
    if (new Set(moves.map(m => m.id)).size !== moves.length) throw Error("Repeated move");
    species.add(base); if (item.id) items.add(item.id);
    return {...mon, species: s.name, name: "", item: mon.item ? item.name : "", ability: ability.name,
      nature: nature.name, moves: moves.map(m => m.name), happiness: mon.happiness ?? 255, plainPP: true};
  });
  const errors = legal({...q, team});
  if (errors.length) throw Error(errors.join(" / "));
  return team;
}
function gen1Script(side, rng, entered) {
  // AIEnemyTrainerChooseMoves with the league's layers. Trainer items and switches are left out.
  const req = side.activeRequest, b = side.battle, foe = side.foe.active[0];
  if (req.forceSwitch) return "switch " + (side.pokemon.findIndex(p => !p.fainted && !p.isActive) + 1);
  const layers = {Lorelei: [1, 2, 3], Bruno: [1], Agatha: [1], Lance: [1, 3], Rival3: [1, 3]}[side.battle.trainer] || [1, 3];
  const slots = req.active[0].moves.map((m, i) => ({m: b.dex.moves.get(m.id), i, off: m.disabled || m.pp === 0, score: 10})).filter(x => !x.off);
  if (!slots.length || req.active[0].moves.length === 1) return "move 1";
  const effect = m => {
    if (!b.dex.getImmunity(m.type, foe.species)) return 0;
    // The game looks only at the first matching row of its type table; use the product.
    return 2 ** b.dex.getEffectiveness(m.type, foe.species);
  };
  for (const x of slots) {
    if (layers.includes(1) && foe.status && x.m.category === "Status" && ["slp", "psn", "tox", "par"].includes(x.m.status)) x.score += 5;
    if (layers.includes(2) && b.turn - entered === 1 && x.m.category === "Status" && x.m.boosts) x.score--;
    if (layers.includes(3)) {
      const e = effect(x.m);
      if (e > 1) x.score--;
      if (e < 1 && slots.some(y => y !== x && y.m.type !== x.m.type && y.m.category !== "Status")) x.score++;
    }
  }
  const low = Math.min(...slots.map(x => x.score)), tied = slots.filter(x => x.score === low);
  return "move " + (tied[Math.floor(rng() * tied.length)].i + 1);
}
function play(q, look) {
  const b = new Match({formatid: "gen" + Dex.mod(q.rules).gen + "customgame", format: format(q.rules), seed: q.seed,
    p1: {name: "p1", team: structuredClone(q.team)}, p2: {name: "p2", team: structuredClone(q.rival)}});
  b.trainer = q.trainer;
  const rng = stream(q.aiSeed >>> 0), mine = controller(q.player, q), other = q.choices === "entrant" ? controller(q.rivalPlayer, {...q, tune: q.rivalTune, aiSeed: q.rivalAiSeed ?? q.aiSeed}) : PLAYERS.estimate();
  let entered = 0, active = null;
  const fallbacks = [0, 0];
  const reply = side => {
    if (q.choices === "gen3-script") return script.choose(tables, side, rng, {remember: true});
    if (q.choices === "gen1-script") {
      if (side.active[0] !== active) { active = side.active[0]; entered = b.turn; }
      return gen1Script(side, rng, entered);
    }
    return other(side);
  };
  try {
    let n = 0;
    while (!b.ended && b.turn <= q.turns) {
      if (n++ > 4 * q.turns + 100) throw Error("Too many requests");
      look?.(b);
      const waiting = b.sides.map(s => s.activeRequest && !s.activeRequest.wait);
      const picks = [waiting[0] ? mine(b.p1) : null, waiting[1] ? reply(b.p2) : null];
      for (let i = 0; i < 2; i++) {
        let tries = 0;
        while (picks[i] && !b.sides[i].choose(picks[i])) {
          // Hidden trapping or Imprison appears only after a refused choice.
          if (tries++ > 5) throw Error(`${picks[i]}: ${b.sides[i].choice.error}`);
          picks[i] = i ? reply(b.p2) : mine(b.p1);
          if (tries > 3) { picks[i] = "default"; fallbacks[i]++; }
        }
      }
      b.commitChoices();
    }
    return {winner: b.winner || "", turns: b.turn, capped: !b.ended, ...(q.audit ? {fallbacks} : {}), ...(q.trace ? {log: b.log.filter(x => !x.startsWith("|t:"))} : {}),
      left: b.p1.pokemonLeft, by: b.p2.active[0]?.species.name, lost: b.p1.active[0]?.species.name};
  } finally { b.destroy(); }
}
function run(q) {
  // One streak. The caller supplies native parties; a climb makes its own.
  const played = [];
  for (let i = 0; i < q.limit; i++) {
    const spot = q.battles ? q.battles[i] : {seed: q.seeds[i].slice(0, 4), aiSeed: q.seeds[i][4]};
    const rival = q.battles ? spot.rival.map(m => complete(q.rules, m)) :
      generated({rules: q.rules, banned: q.banned, seed: q.seeds[i].slice(5), level: q.start + q.rise * i});
    const r = play({...q, rival, seed: spot.seed, aiSeed: spot.aiSeed, trainer: spot.trainer});
    played.push(r);
    if (r.capped || r.winner !== "p1") break;
  }
  return played;
}
// Positions from one battle between generated teams, for training the critic. Hand value is
// what the look-ahead player uses at the end of an unfinished trial.
function positions(q) {
  const {features} = require("./critic"), {value} = require("./search_player"), seen = [], keep = stream(q.aiSeed ^ 0x1d872b41);
  const team = q.team || generated({...q, seed: q.words.slice(0, 4), level: q.levels[0]});
  const rival = generated({...q, seed: q.words.slice(4), level: q.levels[1]});
  const r = play({...q, team, rival, choices: "entrant"}, b => {
    if (b.requestState === "move") seen.push([keep(), b.turn, features(b, b.p1), features(b, b.p2), value(b, "p1", 0)]);
  });
  const some = seen.sort((x, y) => x[0] - y[0]).slice(0, q.keep).map(x => x.slice(1));
  return {won: r.capped || !r.winner ? 0.5 : r.winner === "p1" ? 1 : 0, turns: r.turns, some};
}
// The opening command alone, for checking what a player can see.
function first(q) {
  const b = new Match({formatid: "gen" + Dex.mod(q.rules).gen + "customgame", format: format(q.rules), seed: q.seed,
    p1: {name: "p1", team: structuredClone(q.team)}, p2: {name: "p2", team: structuredClone(q.rival)}});
  try { return controller(q.player, q)(b.p1); } finally { b.destroy(); }
}
function struggle(q) {
  const mon = {species: "Snorlax", ability: "Immunity", nature: "Hardy", level: 50, moves: ["Splash"], item: "", evs: {}, ivs: {}};
  const b = new Match({format: format(q.rules), formatid: "gen3customgame", seed: [1, 2, 3, 4],
    p1: {name: "p1", team: [structuredClone(mon)]}, p2: {name: "p2", team: [structuredClone(mon)]}});
  try {
    const [me, foe] = [b.p1.active[0], b.p2.active[0]];
    for (const slot of me.moveSlots) slot.pp = 0;
    b.makeRequest("move");
    b.choose("p1", "move 1"); b.choose("p2", "move 1");
    return {dealt: foe.maxhp - foe.hp, cost: me.maxhp - me.hp, most: me.maxhp};
  } finally { b.destroy(); }
}
// Public facts about a species, for questions that limit which teams may enter.
function facts(q) {
  const dex = Dex.mod(q.rules);
  return Object.fromEntries(q.species.map(name => {
    const s = dex.species.get(name);
    return [name, {types: s.types, stats: Object.values(s.baseStats).reduce((a, x) => a + x, 0) - (dex.gen === 1 ? s.baseStats.spd : 0),
      legendary: s.tags.some(t => /Legendary|Mythical/.test(t))}];
  }));
}
// What the public log has told our side after some turns, beside the truth.
function told(q) {
  const plan = require("./plan_player");
  const b = new Match({formatid: "gen" + Dex.mod(q.rules).gen + "customgame", format: format(q.rules), seed: q.seed,
    p1: {name: "p1", team: structuredClone(q.team)}, p2: {name: "p2", team: structuredClone(q.rival)}});
  try {
    while (!b.ended && b.turn <= q.turns) {
      for (const side of b.sides) { const c = plan.choose(side); if (c && !side.choose(c)) side.choose("default"); }
      b.commitChoices();
    }
    const m = plan.watch(b.p1), strip = x => x.slice(5);
    return {items: [...m.items].map(([k, v]) => [strip(k), v]), abilities: [...m.abilities].map(([k, v]) => [strip(k), v]),
      moves: [...m.seen].map(([k, v]) => [strip(k), [...v.keys()]]),
      truth: b.p2.pokemon.map(p => ({name: p.name, item: id(p.set.item), ability: id(p.set.ability), moves: p.set.moves.map(id)}))};
  } finally { b.destroy(); }
}
const jobs = {prepare, positions, told, facts, first, struggle, run, play, legal, generated, complete: q => q.team.map(m => complete(q.rules, m))};
readline.createInterface({input: process.stdin}).on("line", line => {
  let out;
  try { const q = JSON.parse(line); out = {ok: jobs[q.job](q)}; } catch (e) { out = {error: String(e.message).split("\n")[0]}; }
  console.log(JSON.stringify(out));
});

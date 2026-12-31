"use strict";
// Look ahead by playing the battle out. Before each choice, replace everything the player
// cannot know with a guess that fits what it has seen, then try each command on the same
// guesses and the same luck. The plan player's command stands unless another does better.
const plan = require("./plan_player");
const estimate = require("./generation_policy").choose;
const id = x => String(x).toLowerCase().replace(/[^a-z0-9]/g, "");

function commands(side) {
  const req = side.activeRequest, out = [];
  if (!req || req.wait) return out;
  const forced = Boolean(req.forceSwitch?.[0]);
  if (!forced) {
    req.active[0].moves.forEach((m, i) => { if (!m.disabled && m.pp !== 0) out.push("move " + (i + 1)); });
    if (!out.length) out.push("move 1");
  }
  if (forced || !(req.active[0].trapped || req.active[0].maybeTrapped))
    side.pokemon.forEach((p, i) => { if (!p.fainted && !p.isActive) out.push("switch " + (i + 1)); });
  return out;
}
// Overwrite one opposing Pokémon with a guessed set, keeping only what is public.
function disguise(b, p, set, uses, seen) {
  const copy = new p.constructor({...structuredClone(set), level: p.level}, p.side);
  const share = p.hp / p.maxhp;
  for (const k of ["set", "baseStoredStats", "maxhp", "baseMaxhp", "ability", "baseAbility", "happiness", "hpType", "hpPower", "baseHpType", "baseHpPower"])
    p[k] = copy[k];
  for (const k in copy.storedStats) p.storedStats[k] = copy.storedStats[k];
  p.speed = copy.speed;
  p.hp = p.fainted ? 0 : Math.max(1, Math.round(share * p.maxhp));
  // A held item is announced only when it acts, so guess it until it is spent.
  if (!p.lastItem && !p.usedItemThisTurn) p.item = copy.item;
  p.baseMoveSlots = copy.baseMoveSlots;
  for (const slot of p.baseMoveSlots) {
    slot.pp = slot.maxpp = b.dex.moves.get(slot.id).pp;
    slot.pp = Math.max(0, slot.pp - (uses?.get(slot.id) || 0));
  }
  p.moveSlots = p.baseMoveSlots.slice();
  if (!seen) for (const k of ["species", "baseSpecies", "types", "baseTypes", "gender", "details", "weighthg", "addedType", "apparentType"])
    if (k in copy) p[k] = copy[k];
}
function relabel(p, rng) {
  // Neither player sees how long sleep or confusion will last.
  if (p.status === "slp" && p.statusState.startTime) {
    const gone = p.statusState.startTime - p.statusState.time, most = p.battle.gen === 1 ? 7 : p.battle.gen === 2 ? 6 : 5;
    const left = 1 + Math.floor(rng() * Math.max(1, most - gone));
    if (p.statusState.source !== p) { p.statusState.time = left; p.statusState.startTime = gone + left; }
  }
  if (p.volatiles.confusion?.time) p.volatiles.confusion.time = 1 + Math.floor(rng() * 4);
}
// A set names the type of its Hidden Power, which the battle never announces.
const named = (x, k) => id(x) === k || k === "hiddenpower" && id(x).startsWith(k);
function guessTeam(b, m, sets, rng, enemy) {
  const pick = list => list[Math.floor(rng() * list.length)];
  const foes = enemy.pokemon, seenNames = new Set();
  for (const p of foes) if (m.appeared.has(p.position0)) seenNames.add(p.species.baseSpecies);
  const taken = new Set(seenNames);
  for (const p of foes) {
    const seen = m.appeared.has(p.position0);
    const key = enemy.id + "a: " + p.name, uses = m.seen.get(key) || new Map();
    const item = m.items.get(key), ability = m.abilities.get(key);
    let set;
    if (seen) {
      const same = sets.filter(s => b.dex.species.get(s.species).baseSpecies === p.baseSpecies.baseSpecies);
      const known = [...uses.keys()].filter(k => k !== "struggle");
      const moves = same.filter(s => known.every(k => s.moves.some(x => named(x, k))));
      const exact = moves.filter(s => (!item || id(s.item) === item) && (!ability || id(s.ability) === ability));
      const fits = exact.length ? exact : moves;
      set = structuredClone(pick(fits.length ? fits : same.length ? same : [null]) || {...pick(sets), species: p.baseSpecies.name, moves: [], ability: Object.values(p.baseSpecies.abilities)[0]});
      if (!fits.length) set.moves = [...known, ...set.moves.filter(x => !known.some(k => named(x, k)))].slice(0, 4);
      if (!set.moves.length) set.moves = ["return"];
      set.gender = p.gender;
    } else {
      if (!sets.some(s => !taken.has(b.dex.species.get(s.species).baseSpecies))) throw Error("Too few distinct species in opponent prior");
      do set = pick(sets); while (taken.has(b.dex.species.get(set.species).baseSpecies));
      taken.add(b.dex.species.get(set.species).baseSpecies);
    }
    disguise(b, p, set, uses, seen);
    if (item !== undefined) p.item = item;
    if (ability) p.ability = p.baseAbility = ability;
  }
}
function value(b, name, seat) {
  if (b.ended) return b.winner === name ? 1 : 0;
  const part = side => side.pokemon.reduce((n, p) => n + (p.fainted ? 0 : 0.4 + 0.6 * p.hp / p.maxhp), 0) / side.pokemon.length;
  return Math.min(0.95, Math.max(0.05, 0.5 + 0.5 * (part(b.sides[seat]) - part(b.sides[seat].foe))));
}
// `depth` is how many turns each trial plays; `judge` then gives this side's chance from there.
// `tough` is the share of trials against the plan player rather than the simple one, and
// `margin` is the gain a command needs before it replaces the plan's.
function player(Battle, {pool, seed, samples, depth = 40, judge, tough = 0.5, margin = 0.04}) {
  let s = seed >>> 0;
  const rng = () => (s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296;
  const appeared = new Set();
  return side => {
    const b = side.battle, req = side.activeRequest;
    if (!req || req.wait) return null;
    const usual = plan.choose(side);
    const seat = side.n, enemy = side.foe;
    enemy.pokemon.forEach((p, i) => { p.position0 ??= i; });
    appeared.add(enemy.active[0].position0);
    const options = commands(side);
    if (options.length < 2 || req.teamPreview || enemy.active[0].transformed || side.active[0].transformed) return usual;
    const state = b.toJSON();
    // A delayed hit can annotate the previous move before a trial logs a new one.
    // Discard the trial's log cursor along with its history. Leave the live battle intact.
    state.log = []; state.inputLog = []; state.lastMoveLine = -1;
    const m = {...plan.watch(side), appeared};
    const worlds = Array.from({length: samples}, () => ({
      luck: [0, 0, 0, 0].map(() => Math.floor(rng() * 65536)), guess: Math.floor(rng() * 2 ** 32), tough: rng() < tough}));
    const trial = (choice, w) => {
      const c = Battle.fromJSON(structuredClone(state));
      let g = w.guess;
      const draw = () => (g = (Math.imul(1664525, g) + 1013904223) >>> 0) / 4294967296;
      try {
        const own = c.sides[seat], rival = own.foe;
        rival.pokemon.forEach((p, i) => { p.position0 = enemy.pokemon[i].position0; });
        guessTeam(c, m, pool, draw, rival);
        for (const x of c.sides) for (const p of x.pokemon) relabel(p, draw);
        c.resetRNG(w.luck.join(","));
        // The opponent's request lists its real moves, so rebuild it from the guess.
        c.makeRequest(c.requestState);
        plan.adopt(own, side);
        const stop = b.turn + depth, foe = w.tough ? plan.choose : estimate;
        for (let n = 0; !c.ended && c.turn < stop && n < 200; n++) {
          const picks = [];
          picks[seat] = n ? plan.choose(own) : choice;
          picks[1 - seat] = foe(rival);
          for (let i = 0; i < 2; i++) if (picks[i] && c.sides[i].activeRequest && !c.sides[i].activeRequest.wait && !c.sides[i].choose(picks[i])) c.sides[i].choose("default");
          c.commitChoices();
        }
        return judge && !c.ended ? judge(c, own) : value(c, side.name, seat);
      } finally { c.destroy(); }
    };
    const base = worlds.map(w => trial(usual, w));
    // No trial can score above 1, so room[i] is the most an option can gain in world i.
    const room = base.map(x => 1 - x), order = worlds.map((_, i) => i).sort((x, y) => room[y] - room[x]);
    const total = room.reduce((a, x) => a + x, 0);
    let best = usual, top = 0;
    for (const o of options) {
      if (o === usual) continue;
      // Stop as soon as winning every remaining world would still not be enough.
      const d = [], enough = Math.max(margin, top) * samples - 1e-9;
      let most = total;
      for (const i of order) {
        if (most < enough) break;
        d[i] = trial(o, worlds[i]) - base[i];
        most += d[i] - room[i];
      }
      if (most < enough) continue;
      const mean = d.reduce((a, x) => a + x, 0) / d.length;
      const spread = Math.sqrt(d.reduce((a, x) => a + (x - mean) ** 2, 0) / (d.length - 1) / d.length);
      // Ask for more than a lucky lead before leaving the plan.
      if (mean > margin && mean > spread && mean > top) { best = o; top = mean; }
    }
    return best;
  };
}
module.exports = {player, commands, value, guessTeam, relabel};

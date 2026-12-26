"use strict";
// Look ahead for any general player. The opponent's team is hidden, so each choice is tried in several copies of the
// battle, and in each copy everything hidden is replaced by a guess that fits what was seen. The program then plays
// both sides of every copy. It leaves its own choice only for one that does clearly better on the same guesses and luck.
const {player} = require("./view");
const {guessTeam, relabel} = require("../search_player");
// How long these last is drawn by the game and never announced.
const TIMED = ["partiallytrapped", "encore", "disable", "uproar", "lockedmove"];
// After "|split|" comes a private line with exact HP, then the public one.
const shown = log => log.filter((x, i) => !x.startsWith("|split|") && !log[i - 1]?.startsWith("|split|"));
const left = s => s.pokemon.reduce((sum, p) => sum + p.hp / p.maxhp, 0) / s.pokemon.length;
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

// `sets` are the sets the opponent may have, `guesses` the copies per option, `turns` the most a copy plays, and
// `margin` the gain in health left, in full teams, that a change of mind needs. `against` makes the opponent's player
// in the copies, in place of the program itself. That is fair only if the real opponent is known.
function ahead(Battle, fresh, {sets, seed, guesses = 8, turns = 300, margin = 0.05, against = () => player(fresh)}) {
  const own = player(fresh), tally = {choices: 0, tried: 0, changed: 0, turns: 0};
  let s = seed >>> 0;
  const next = x => (Math.imul(1664525, x) + 1013904223) >>> 0;
  const draw = () => (s = next(s)) / 4294967296;

  // One copy of the battle, with everything this player cannot know replaced by the guess that `world` stands for.
  function guessed(state, side, world) {
    const c = Battle.fromJSON(structuredClone(state)), rival = c.sides[side.n].foe, appeared = new Set();
    let g = world.guess;
    const luck = () => (g = next(g)) / 4294967296;
    const share = rival.pokemon.map(p => Math.ceil(48 * p.hp / p.maxhp));
    rival.pokemon.forEach((p, i) => { p.position0 = i; if (p.isActive || p.previouslySwitchedIn) appeared.add(i); });
    guessTeam(c, {...own.memory(side), appeared}, sets, luck, rival);
    rival.pokemon.forEach((p, i) => {
      // Health is public only in 48ths.
      p.hp = share[i] && Math.max(1, Math.floor(share[i] * p.maxhp / 48));
      if (!appeared.has(i)) { p.name = p.species.baseSpecies; p.fullname = `${rival.id}: ${p.name}`; }
      if (p.volatiles.substitute) p.volatiles.substitute.hp = Math.floor(p.maxhp / 4);
      // Being held to one move would give a Choice item away.
      delete p.volatiles.choicelock;
    });
    for (const x of c.sides) for (const p of x.pokemon) {
      relabel(p, luck);
      for (const k of TIMED) if (p.volatiles[k]?.duration) p.volatiles[k].duration = 1 + Math.floor(luck() * 3);
    }
    c.resetRNG(world.luck.join(","));
    // The opponent's request lists its real moves, so it is made again from the guess.
    c.makeRequest(c.requestState);
    return c;
  }
  // Take `option` in one copy and play on. The result is this side's health left minus the opponent's, in full teams.
  function trial(state, side, option, world) {
    const c = guessed(state, side, world), me = c.sides[side.n], who = [];
    try {
      who[side.n] = own.fork(side, me, option);
      who[1 - side.n] = against();
      const start = c.turn;
      for (let n = 0; !c.ended && c.turn < start + turns && n < 4 * turns + 100; n++) {
        const waiting = c.sides.map(x => x.activeRequest && !x.activeRequest.wait);
        const picks = c.sides.map((x, i) => !waiting[i] ? null : x === me && !n ? option : who[i](x));
        c.sides.forEach((x, i) => { if (picks[i] && !x.choose(picks[i]) && !x.choose(who[i](x))) x.choose("default"); });
        c.commitChoices();
      }
      tally.turns += c.turn - start;
      return left(me) - left(me.foe);
    } finally { c.destroy(); }
  }
  const choose = side => {
    const usual = own(side), b = side.battle;
    tally.choices++;
    if (usual === null || side.activeRequest.teamPreview) return usual;
    const others = own.options().filter(x => x !== usual);
    // An action the opponent has already chosen this turn is hidden, and so is what a transformed Pokémon really is.
    const waits = b.queue.list.some(x => x.pokemon?.side === side.foe && ["move", "switch"].includes(x.choice));
    if (!others.length || waits || side.active[0].transformed || side.foe.active[0].transformed) return usual;
    tally.tried++;
    const state = b.toJSON();
    // The copies must not show exact HP in the log, as the game's own test format does.
    Object.assign(state, {log: shown(b.log), inputLog: [], lastMoveLine: -1, debugMode: false, reportExactHP: false});
    const worlds = Array.from({length: guesses}, () => ({guess: Math.floor(draw() * 2 ** 32), luck: [0, 0, 0, 0].map(() => Math.floor(draw() * 65536))}));
    const base = [], gain = new Map(others.map(x => [x, []]));
    worlds.forEach((w, i) => {
      // After half the guesses, only options that look better so far are tried further.
      if (i === guesses >> 1) for (const [x, d] of gain) if (mean(d) <= 0) gain.delete(x);
      if (!gain.size) return;
      base[i] = trial(state, side, usual, w);
      for (const [x, d] of gain) d.push(trial(state, side, x, w) - base[i]);
    });
    let best = usual, top = margin;
    for (const [x, d] of gain) {
      const m = mean(d), error = Math.sqrt(d.reduce((sum, y) => sum + (y - m) ** 2, 0) / (d.length - 1) / d.length);
      if (m > top && m > error) { best = x; top = m; }
    }
    if (best !== usual) { tally.changed++; own.took(side, best); }
    choose.last = {usual, best, gain};
    return best;
  };
  choose.tally = tally;
  return choose;
}
module.exports = {ahead};

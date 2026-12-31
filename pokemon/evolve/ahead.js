"use strict";
// Look ahead for any general player. The opponent's team is hidden, so each choice is tried in several copies of the
// battle, and in each copy everything hidden is replaced by a guess that fits what was seen. The program then plays
// this side of every copy, and a player from `library` the other. It leaves its own choice only for one that does clearly
// better on the same guesses and luck.
const {player, looked} = require("./view");
const {guessTeam, relabel} = require("../search_player");
const {drive} = require("../match");
// How long these last is drawn by the game and never announced.
const TIMED = ["partiallytrapped", "encore", "disable", "uproar", "lockedmove"];
// After "|split|" comes a private line with exact HP, then the public one.
const shown = log => log.filter((x, i) => !x.startsWith("|split|") && !log[i - 1]?.startsWith("|split|"));
const left = s => s.pokemon.reduce((sum, p) => sum + p.hp / p.maxhp, 0) / s.pokemon.length;
const id = x => String(x || "").toLowerCase().replace(/[^a-z0-9]/g, "");
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

// What an option gains over another in each copy, from their results `rows[player][copy]`: (1 - cover) times the mean over the players that
// may answer, and cover times each option's own worst player. Their mean is the difference of the two scores.
function guarded(rows, base, cover) {
  const worst = r => r.reduce((k, x, j) => mean(x) < mean(r[k]) ? j : k, 0), a = worst(rows), b = worst(base);
  return base[0].map((_, i) => (1 - cover) * mean(rows.map((x, j) => x[i] - base[j][i])) + cover * (rows[a][i] - base[b][i]));
}

// `sets` are the sets the opponent may have, `guesses` the copies per option, `turns` the most a copy plays, and
// `margin` the gain in health left, in full teams, that a change of mind needs, and `sure` how many errors above zero. `library` makes the players the opponent
// may be, at first the program itself. Each counts by how often it would have done what the opponent did, and `slip` is
// the chance that the opponent acts unlike any of them.
// With `cover`, all of `library` answer in every copy, and an option counts by its mean over them and, for that share, by the answer that
// is worst for it. A move that is fine against one expected answer and bad against another likely one is then left alone.
function ahead(Battle, fresh, {sets, seed, guesses = 8, turns = 300, margin = 0.05, slip = 0.2, sure = 1, cover = null, library = [() => player(fresh)], own = player(fresh)}) {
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
    const places = rival.pokemon.map(p => rival.team.indexOf(p.set));
    const {species, moves} = c.dex, dex = {species: {get: x => looked(species, x)}, moves};
    guessTeam({dex}, {...own.memory(side), appeared}, sets, luck, rival);
    // A copy of this copy is built from the sets of the team.
    rival.pokemon.forEach((p, i) => { rival.team[places[i]] = p.set; });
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
    // What a program draws follows from this seed. With that of the real battle we would foresee what the opponent draws.
    c.prngSeed = world.luck.join(",");
    // The opponent's request lists its real moves, so it is made again from the guess.
    c.makeRequest(c.requestState);
    return c;
  }
  // What the opponent did, in words that a guess can match. A Pokémon not seen before has no name yet.
  const known = new Set();
  function did(log) {
    for (const x of log) {
      const [, kind, who = "", what = ""] = x.split("|"), theirs = who.startsWith(foe + "a");
      if (kind === "turn" || theirs && ["cant", "faint", "drag"].includes(kind)) return null;
      if (theirs && kind === "move" && !x.includes("[from]")) return "move " + id(what);
      if (theirs && kind === "switch") return "switch " + (known.has(id(what.split(",")[0])) ? id(what.split(",")[0]) : "");
    }
    return null;
  }
  function would(make, x) {
    const pick = make()(x) || "", [kind, k] = pick.split(" ");
    if (kind === "move") return "move " + (x.activeRequest.active?.[0].moves[k - 1]?.id || "");
    const name = id(x.pokemon[k - 1]?.species.name);
    return "switch " + (known.has(name) ? name : "");
  }
  // Weigh the library by the opponent's last action, then note what each of them would do now.
  const weight = library.map(() => 1 / library.length);
  let foe, asked = null;
  function weigh(side, state, worlds) {
    foe = side.foe.id;
    const act = asked && did(side.battle.log.slice(asked.at));
    if (act) {
      const total = weight.reduce((sum, w, i) => sum + (weight[i] = w * (slip + (1 - slip) * mean(asked.said[i].map(x => +(x === act))))), 0);
      weight.forEach((w, i) => { weight[i] = w / total; });
    }
    for (const x of side.battle.log) if (x.startsWith("|switch|" + foe) || x.startsWith("|drag|" + foe)) known.add(id(x.split("|")[3].split(",")[0]));
    asked = null;
    if (side.battle.requestState === "move") {
      const said = library.map(() => []);
      for (const w of worlds) {
        const c = guessed(state, side, w);
        try { library.forEach((make, i) => said[i].push(would(make, c.sides[1 - side.n]))); } finally { c.destroy(); }
      }
      asked = {at: side.battle.log.length, said};
    }
    // Each player gets its share of the copies, in a random order.
    let sum = 0, i = 0;
    const start = draw(), share = worlds.map((_, k) => {
      while (i < library.length - 1 && (k + start) / worlds.length >= sum + weight[i]) sum += weight[i++];
      return [draw(), i];
    });
    share.sort((x, y) => x[0] - y[0]).forEach(([, i], k) => { worlds[k].foe = i; });
  }
  // The guess and what the opponent does first are the same whatever this side does, so both are worked out once for all options.
  function opened(state, side, world) {
    const battle = guessed(state, side, world), foe = library[world.foe || 0](), rival = battle.sides[1 - side.n];
    const waits = !rival.activeRequest || rival.activeRequest.wait, reply = waits ? null : foe(rival);
    // Whoever plays on in a copy takes along what it noted, and needs no log.
    return {battle, foe, rival, reply, state: Object.assign(battle.toJSON(), {log: [], lastMoveLine: -1})};
  }
  // Take `option` in one copy and play on. The result is this side's health left minus the opponent's, in full teams.
  function trial(side, option, {state, foe, rival, reply}) {
    // The simulator copies all of a state but its log, and the sets, which no battle changes.
    const c = Battle.fromJSON({...state, log: []}), me = c.sides[side.n], who = [], first = [];
    try {
      who[side.n] = own.fork(side, me, option);
      who[1 - side.n] = reply === null || !foe.fork ? foe : foe.fork(rival, me.foe, reply);
      first[side.n] = option;
      if (reply !== null) first[1 - side.n] = reply;
      drive(c, c.turn + turns - 1, i => { const given = first[i]; first[i] = undefined; return given ?? who[i](c.sides[i]); });
      return left(me) - left(me.foe);
    } finally { c.destroy(); }
  }
  // The copies need the position and the public log. They must not show exact HP in it, as the game's own test format does.
  const position = b => Object.assign(b.toJSON(), {log: shown(b.log), inputLog: [], lastMoveLine: -1, debugMode: false, reportExactHP: false});
  const draws = count => Array.from({length: count}, () => ({guess: Math.floor(draw() * 2 ** 32), luck: [0, 0, 0, 0].map(() => Math.floor(draw() * 65536))}));
  // An action the opponent has already chosen this turn is hidden, and so is what a transformed Pokémon really is.
  const unclear = side => side.battle.queue.list.some(x => x.pokemon?.side === side.foe && ["move", "switch"].includes(x.choice)) || side.active[0].transformed || side.foe.active[0].transformed;
  // What `usual` came to in each copy, and what each of `others` gains over it on the same guess and luck.
  // With `sift`, only options that look better after half the guesses are tried further.
  function compare(side, state, usual, others, worlds, sift) {
    if (cover !== null) return covered(side, state, usual, others, worlds, sift);
    const base = [], gain = new Map(others.map(x => [x, []]));
    worlds.forEach((w, i) => {
      if (sift && i === worlds.length >> 1) for (const [x, d] of gain) if (mean(d) <= 0) gain.delete(x);
      if (!gain.size) return;
      const start = opened(state, side, w);
      try {
        base[i] = trial(side, usual, start);
        for (const [x, d] of gain) d.push(trial(side, x, start) - base[i]);
      } finally { start.battle.destroy(); }
    });
    return {base, gain};
  }
  // The same against every player of the library: `came` keeps, per option and player, what each copy came to.
  function covered(side, state, usual, others, worlds, sift) {
    const came = new Map([usual, ...others].map(x => [x, library.map(() => [])]));
    const drop = () => { for (const x of others) if (came.has(x) && mean(guarded(came.get(x), came.get(usual), cover)) <= 0) came.delete(x); };
    worlds.forEach((w, i) => {
      if (sift && i === worlds.length >> 1) drop();
      if (came.size < 2) return;
      // Players that answer alike share one trial.
      const same = new Map();
      library.forEach((_, j) => {
        const start = opened(state, side, {...w, foe: j});
        try {
          const seen = same.get(start.reply) || new Map([...came.keys()].map(x => [x, trial(side, x, start)]));
          same.set(start.reply, seen);
          for (const [x, rows] of came) rows[j].push(seen.get(x));
        } finally { start.battle.destroy(); }
      });
    });
    const base = came.get(usual); came.delete(usual);
    return {base, gain: new Map([...came].map(([x, rows]) => [x, guarded(rows, base, cover)]))};
  }
  const choose = side => {
    const usual = own(side), b = side.battle;
    if (usual === null || side.activeRequest.teamPreview) return usual;
    const others = own.options().filter(x => x !== usual);
    if (!others.length || unclear(side)) return usual;
    const state = position(b), worlds = draws(guesses);
    if (library.length > 1 && cover === null) weigh(side, state, worlds);
    const {gain} = compare(side, state, usual, others, worlds, true);
    let best = usual, top = margin;
    for (const [x, d] of gain) {
      const m = mean(d), error = Math.sqrt(d.reduce((sum, y) => sum + (y - m) ** 2, 0) / (d.length - 1) / d.length);
      if (m > top && m > sure * error) { best = x; top = m; }
    }
    if (best !== usual) own.took(side, best);
    choose.last = {usual, best, gain, weight: weight.slice()};
    return best;
  };
  // For `blame.js`: what other options would have come to after `own` chose `usual`. Null where that cannot be told.
  return Object.assign(choose, {tell: (side, usual, others, count) => unclear(side) ? null : compare(side, position(side.battle), usual, others, draws(count), false)});
}
module.exports = {ahead, guarded};

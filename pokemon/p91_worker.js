"use strict";
// Replay Tower battles with forced commands and fresh luck from a chosen decision.
// emerald_worker.js stays untouched because earlier results record its digest.
const path = require("node:path");
const { Battle } = require(process.argv[2]);
const { PRNG } = require(path.join(process.argv[2], "prng"));
const script = require("./emerald_script");
const tables = script.load(process.argv[3]);
const player = require("./emerald_player");
class Frontier extends Battle {
  calculatePP(move) {
    return move.pp;
  }
  start() {
    for (const side of this.sides) for (const mon of side.pokemon) mon.ppUps.fill(0);
    super.start();
  }
}
const OPTIONS = { remember: undefined, dynamicMoves: true, buildAware: true };

function legal(side) {
  const req = side.activeRequest;
  if (!req || req.wait) return [];
  const forced = Boolean(req.forceSwitch?.[0]), out = [];
  if (!forced) {
    req.active[0].moves.forEach((m, i) => {
      if (!m.disabled && m.pp !== 0) out.push("move " + (i + 1));
    });
    if (!out.length) out.push("move 1");
  }
  if (forced || (!req.active[0].trapped && !side.active[0].trapped))
    side.pokemon.forEach((p, i) => {
      if (!p.fainted && !p.isActive) out.push("switch " + (i + 1));
    });
  return out;
}

// `forced` maps a request index to our command. `reseed` replaces both random
// streams just before one request, so everything after it has new luck.
// `stop` returns the usual and legal commands at one request without playing it.
function play({ team, rival, seed, aiSeed, forced = {}, reseed, stop, detail }) {
  const b = new Frontier({
    formatid: "gen3customgame",
    seed,
    p1: { name: "p1", team: structuredClone(team) },
    p2: { name: "p2", team: structuredClone(rival) },
  });
  b.emeraldBar = true;
  const rng = () => (aiSeed = (Math.imul(1664525, aiSeed) + 1013904223) >>> 0) / 4294967296;
  const faints = [];
  try {
    for (let at = 0; !b.ended && b.turn <= 1000; at++) {
      if (at > 4000) throw Error("Excessive requests");
      const usual = player.choose(b.p1, OPTIONS);
      if (stop === at) return { usual, choices: legal(b.p1), active: b.p1.active[0].species.name, foe: b.p2.active[0].species.name, turn: b.turn };
      if (reseed?.at === at) {
        b.prng = new PRNG(reseed.seed);
        aiSeed = reseed.aiSeed;
      }
      const override = forced[at];
      const select = [
        () => override ?? player.choose(b.p1, OPTIONS),
        () => script.choose(tables, b.p2, rng, { remember: true }),
      ];
      const choices = [override ?? usual, select[1]()];
      if (override?.startsWith("switch ")) player.noteSwitch(b.p1);
      const foe = b.p2.active[0].species.name;
      for (let i = 0; i < 2; i++) {
        const side = b.sides[i], rejected = new Set();
        while (choices[i] && !side.choose(choices[i])) {
          // A sampled opponent may trap us where the real one would not.
          if (i === 0 && override?.startsWith("switch ") && choices[0] === override && /trapped/i.test(side.choice.error)) {
            choices[0] = usual;
            continue;
          }
          const slot = /^move ([1-4])$/.exec(choices[i]);
          if (!slot || rejected.has(slot[1]) || !/^Can't move: .* is disabled$/.test(side.choice.error) ||
              !side.activeRequest.active[0].moves[Number(slot[1]) - 1]?.disabled)
            throw Error(JSON.stringify({ seed, turn: b.turn, side: i, choices, error: side.choice.error }));
          rejected.add(slot[1]);
          // A forced command that turns out disabled falls back to the usual player.
          choices[i] = i === 0 ? player.choose(b.p1, OPTIONS) : select[i]();
        }
      }
      if (!b.allChoicesDone()) throw Error("Missing choice " + seed);
      b.commitChoices();
      if (detail) for (const p of b.p1.pokemon)
        if (p.fainted && !faints.some((f) => f.mon === p.species.name)) faints.push({ mon: p.species.name, foe });
    }
    const capped = !b.ended || b.turn > 1000;
    return { win: !capped && b.winner === "p1", winner: b.winner || "", capped, turn: b.turn, faints };
  } finally {
    b.destroy();
  }
}

// Small deterministic stream for luck labels supplied by Python.
function* words(x) {
  for (;;) {
    x = (x + 0x6d2b79f5) >>> 0;
    let t = Math.imul(x ^ (x >>> 15), 1 | x);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    yield (t ^ (t >>> 14)) >>> 0;
  }
}
function luck(gen) {
  const next = () => gen.next().value;
  return { seed: [next() & 65535, next() & 65535, next() & 65535, next() & 65535], aiSeed: next() };
}

function estimate(game, forced, at, choices, seeds) {
  return choices.map((c) => {
    let won = 0;
    for (const s of seeds) won += Number(play({ ...game, forced: { ...forced, [at]: c }, reseed: { at, ...s } }).win);
    return won / seeds.length;
  });
}

function rollout({ game, stream, tries, check, margin }) {
  const gen = words(stream), forced = {}, changes = [];
  let games = 0, decisions = 0;
  for (let at = 0; at <= 400; at++) {
    const node = play({ ...game, forced, stop: at });
    if (node.usual === undefined) return { win: node.win, capped: node.capped, turn: node.turn, changes, games, decisions };
    if (node.usual === null || node.choices.length < 2) continue;
    decisions++;
    const seeds = Array.from({ length: tries }, () => luck(gen));
    const q = estimate(game, forced, at, node.choices, seeds);
    games += q.length * tries;
    const usual = node.choices.indexOf(node.usual);
    if (usual < 0) throw Error("Usual command missing from legal set");
    let best = -1;
    q.forEach((v, i) => { if (i !== usual && (best < 0 || v > q[best])) best = i; });
    forced[at] = node.usual;
    if (q[best] <= q[usual]) continue;
    // The best of several noisy averages is flattered. Confirm it on new luck
    // before switching, then measure the gain on luck used for neither choice.
    const pair = [node.usual, node.choices[best]];
    const compare = () => {
      const [x, y] = estimate(game, forced, at, pair, Array.from({ length: check }, () => luck(gen)));
      games += 2 * check;
      return y - x;
    };
    const confirm = compare();
    if (confirm < margin) continue;
    forced[at] = pair[1];
    changes.push({ at, turn: node.turn, usual: pair[0], chosen: pair[1], active: node.active, foe: node.foe, first: q[best] - q[usual], confirm, fresh: compare() });
  }
  return { win: false, capped: true, changes, games, decisions };
}

function repeat({ game, stream, n }) {
  const gen = words(stream), wins = [], faints = {};
  let caps = 0;
  for (let i = 0; i < n; i++) {
    const r = play({ ...game, ...luck(gen), detail: true });
    wins.push(Number(r.win));
    caps += Number(r.capped);
    if (!r.win) for (const f of r.faints) faints[f.foe] = (faints[f.foe] || 0) + 1;
  }
  return { wins, caps, faints };
}

// Choose turn 1 by trying each command against possible opposing parties.
function plan(team, game, parties, stream, margin) {
  const real = { ...game, team };
  const node = play({ ...real, stop: 0 });
  const usual = node.choices.indexOf(node.usual);
  if (usual < 0) throw Error("Usual command missing from legal set");
  const gen = words(stream), half = parties.length / 2;
  const draws = parties.map((rival) => ({ team, rival, ...luck(gen) }));
  const rate = (c, from) => {
    let won = 0;
    for (const d of draws.slice(from, from + half)) won += Number(play({ ...d, forced: { 0: c } }).win);
    return won / half;
  };
  const q = node.choices.map((c) => rate(c, 0));
  let best = -1;
  q.forEach((v, i) => { if (i !== usual && (best < 0 || v > q[best])) best = i; });
  if (best < 0 || q[best] <= q[usual]) return null;
  const confirm = rate(node.choices[best], half) - rate(node.usual, half);
  if (confirm < margin) return null;
  return { usual: node.usual, chosen: node.choices[best], active: node.active, foe: node.foe, confirm };
}

function planned({ team, streak, mons, parties, stream, margin }) {
  const changes = [];
  for (let i = 0; i < streak.length; i++) {
    let forced = {};
    if (parties[i]) {
      const change = plan(team, streak[i], parties[i].map((p) => p.map((k) => mons[k])), stream + 1000 * i, margin);
      if (change) {
        forced = { 0: change.chosen };
        changes.push({ battle: i, ...change });
      }
    }
    if (!play({ ...streak[i], team, forced }).win) return { length: i, changes };
  }
  return { length: streak.length, changes };
}

require("node:readline").createInterface({ input: process.stdin }).on("line", (line) => {
  const r = JSON.parse(line);
  console.log(JSON.stringify(r.repeat ? r.repeat.map(repeat) : r.rollout ? rollout(r.rollout) : r.planned ? planned(r.planned) : r.play.map(play)));
});

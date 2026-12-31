"use strict";
// tune.js SHOWDOWN TEAMS.json MINUTES STYLE [WORKERS] : evolves the weights of a style (cross-entropy method). All candidates of a generation play the same battles
// against the same opponents: the simple bot and the four styles as written. Prints a line a generation, and at the end a test on new battles.
const {Worker, isMainThread, parentPort, workerData} = require("node:worker_threads"), path = require("node:path"), fs = require("node:fs");
const A = process.argv.slice(2), {make, STYLES, BASE} = require("./hand"), PAIRS = +(process.env.PAIRS || 120), KEYS = Object.keys(BASE).filter(k => k !== "boom");
if (!isMainThread) {
  process.argv[2] = workerData[0];
  const {Battle, Dex} = require(path.join(workerData[0], "dist/sim")), {general} = require("../../evolve/rulebook"), gen3 = Dex.mod("gen3"), effect = (t, ts) => gen3.getImmunity(t, ts) ? 2 ** gen3.getEffectiveness(t, ts) : 0;
  const all = JSON.parse(fs.readFileSync(workerData[1])), teams = [...all.human, ...all.field];
  const simple = z => { let k = 0, top = -1; z.actions.forEach((a, i) => { const v = a.kind === "move" ? a.damage * (a.accuracy ?? 1) + 0.001 : z.forced ? 1 + z.give[a.to][z.foeActive] - z.take[a.to][z.foeActive] : -1; if (v > top) { top = v; k = i; } }); return k; };
  const rivals = {simple, ...Object.fromEntries(Object.entries(STYLES).map(([k, v]) => [k, make(v, effect)]))}, names = Object.keys(rivals);
  parentPort.on("message", ({id, weights, seed, pairs}) => {
    let r = seed; const draw = () => (r = (r * 1103515245 + 12345) % 2147483648) / 2147483648, mine = make(weights, effect), won = {}, n = {};
    for (let g = 0; g < pairs; g++) {
      const a = Math.floor(draw() * teams.length), b = Math.floor(draw() * teams.length), s = [1, 2, 3, 4].map(() => Math.floor(draw() * 65536)), who = names[g % names.length];
      for (const swap of [0, 1]) {
        const x = new Battle({formatid: "gen3ou", seed: s, p1: {name: "p1", team: teams[swap ? b : a]}, p2: {name: "p2", team: teams[swap ? a : b]}}), act = [general(mine, {}), general(rivals[who], {})];
        try {
          while (!x.ended && x.turn < 250) { const p = x.sides.map((side, i) => { if (!side.activeRequest || side.activeRequest.wait) return null; side.luck = draw(); return act[i](side); }); x.sides.forEach((side, i) => { if (p[i] && !side.choose(p[i])) side.choose("default"); }); x.commitChoices(); }
          won[who] = (won[who] || 0) + (x.winner === "p1" ? 1 : x.winner ? 0 : 0.5); n[who] = (n[who] || 0) + 1;
        } catch (e) { won.errors = (won.errors || 0) + 1; n.errors = 1; won.text = String(e.stack).slice(0, 300); }
        x.destroy();
      }
    }
    parentPort.postMessage({id, won, n});
  });
} else (async () => {
  const [S, teams, minutes, style, count] = [path.resolve(A[0]), path.resolve(A[1]), +A[2], A[3], +(A[4] || require("node:os").availableParallelism())], end = Date.now() + minutes * 6e4;
  const workers = Array.from({length: count}, () => new Worker(__filename, {argv: [S], workerData: [S, teams]})), wait = new Map(); let next = 0;
  workers.forEach(w => { w.on("message", m => wait.get(m.id)(m)); w.on("error", e => { console.log("worker", e); process.exit(1); }); });
  const run = (weights, seed, pairs) => new Promise(done => { const id = next++; wait.set(id, done); workers[id % count].postMessage({id, weights, seed, pairs}); });
  // Split over all workers, so that a slow candidate holds nobody up.
  const score = async (weights, seed, pairs) => { const parts = await Promise.all(Array.from({length: count}, (_, k) => run(weights, seed + 7919 * k, Math.ceil(pairs / count)))), won = {}, n = {}; for (const p of parts) for (const k in p.n) { won[k] = (won[k] || 0) + p.won[k]; n[k] = (n[k] || 0) + p.n[k]; } if (won.errors) console.log("errors", won.errors, parts.find(p => p.won.text)?.won.text); delete n.errors; const by = Object.fromEntries(Object.keys(n).map(k => [k, won[k] / n[k]])); return {mean: Object.values(by).reduce((a, b) => a + b, 0) / Object.keys(by).length, by}; };
  const normal = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
  const from = {...BASE, ...STYLES[style]}; let mid = Object.fromEntries(KEYS.map(k => [k, Math.log(Math.max(from[k], 0.02))])), sd = Object.fromEntries(KEYS.map(k => [k, 0.5]));
  for (let g = 0; Date.now() < end; g++) {
    const seed = 1000003 * (g + 1), pop = [mid, ...Array.from({length: 23}, () => Object.fromEntries(KEYS.map(k => [k, mid[k] + sd[k] * normal()])))].map(x => ({x, w: {...from, ...Object.fromEntries(KEYS.map(k => [k, Math.exp(x[k])]))}}));
    await Promise.all(pop.map(async c => { c.s = await score(c.w, seed, PAIRS); }));
    pop.sort((a, b) => b.s.mean - a.s.mean); const best = pop.slice(0, 6);
    for (const k of KEYS) { const v = best.map(c => c.x[k]), m = v.reduce((a, b) => a + b) / 6; mid = {...mid, [k]: 0.3 * mid[k] + 0.7 * m}; sd = {...sd, [k]: 0.4 * sd[k] + 0.6 * Math.max(0.06, Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / 5))}; }
    console.log(JSON.stringify({generation: g, best: +best[0].s.mean.toFixed(3), all: +(pop.reduce((a, c) => a + c.s.mean, 0) / pop.length).toFixed(3), spread: +(Object.values(sd).reduce((a, b) => a + b) / KEYS.length).toFixed(2)}));
  }
  const tuned = {...from, ...Object.fromEntries(KEYS.map(k => [k, +Math.exp(mid[k]).toFixed(3)]))};
  const [a, b] = [await score(from, 77, 10 * PAIRS), await score(tuned, 77, 10 * PAIRS)];
  console.log(JSON.stringify({style, written: a, tuned: b})); console.log("TUNED " + JSON.stringify(tuned)); process.exit(0);
})();

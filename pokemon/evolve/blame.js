"use strict";
// Where a player lost a battle: the battle is played once more, and at some of its choices other actions are tried in copies in which both players play on as they are.
// What the player could not know is replaced in every copy by a guess that fits what it had seen, so an action that was only better because of a secret does not look better.
// A worker like `worker.js`: blame.js SHOWDOWN CODE_DIR
const path = require("node:path"), code = process.argv[3], sim = require(process.argv[2]);
const {battles, drive} = require("../match"), begin = battles(sim);
require(path.join(code, "fast_events")).install(sim);
const {load, player} = require("./view"), {ahead} = require("./ahead"), {rated} = require("./rated");
const round = x => Math.round(x * 1000) / 1000;

// `me` is the seat of the player in `players`. `tests` has [choice, guesses] or [choice, guesses, options], where choices count from 0 as in a trace, and options are places in
// `actions`, without which all are tried. Every row has the choice, the place that was taken, the health left (ours minus theirs, in full teams) that it came to in each copy, and
// what each other option gains over that in the same copy. With `marks`, the player also tells how it rates its actions. The programs in `children` are asked along,
// and say what they would do each time.
function blame({rules, seed, teams, players, me, turns, sets, luck, tests, marks, children = []}) {
  const b = begin({rules, seed, team: teams[0], rival: teams[1]}, false), picks = [], rows = [], start = process.cpuUsage();
  const rival = load(players[1 - me]), foe = player(rival);
  let marked = {};
  const mine = load(players[me]), told = [], shadows = children.map(f => player(load(f))), others = children.map(() => []);
  // An action can be rated more than once, as by a search for the best move and then for the best of all. The last word counts.
  const own = player(marks ? rated(players[me], (k, v) => { marked[k] = v; }) : mine);
  try {
    drive(b, turns, i => {
      const side = b.sides[i];
      if (i !== me) return foe(side);
      marked = {};
      const pick = own(side), options = own.options(), k = picks.length;
      picks.push(options.indexOf(pick));
      if (marks) told.push(options.map((_, n) => typeof marked[n] === "number" ? round(marked[n]) : null));
      shadows.forEach((shadow, n) => { const x = shadow(side); others[n].push(options.indexOf(x)); if (x !== pick) shadow.took(side, pick); });
      for (const [at, count, some] of tests) {
        const rest = (some ? some.map(n => options[n]) : options).filter(x => x !== pick);
        if (at !== k || !rest.length) continue;
        // Each test has luck of its own, whatever else is asked.
        const look = ahead(sim.Battle, mine, {sets, seed: luck + 7919 * k, turns: turns + 1 - b.turn, library: [() => player(rival)], own});
        const found = look.tell(side, pick, rest, count);
        if (found) rows.push({choice: k, picked: options.indexOf(pick), base: found.base.map(round), gain: Object.fromEntries([...found.gain].map(([x, d]) => [options.indexOf(x), d.map(round)]))});
      }
      return pick;
    });
    const c = process.cpuUsage(start);
    return {picks, won: b.winner === "p1" ? 1 : b.winner === "p2" ? 0 : 0.5, length: b.turn, rows, told, others, cpu: (c.user + c.system) / 1e6};
  } finally { b.destroy(); }
}
require("node:readline").createInterface({input: process.stdin}).on("line", line => {
  let out;
  try { out = {ok: blame(JSON.parse(line))}; } catch (e) { out = {error: String(e.message).split("\n")[0]}; }
  process.stdout.write(JSON.stringify({...out, cpu: out.ok?.cpu || 0}) + "\n");
});

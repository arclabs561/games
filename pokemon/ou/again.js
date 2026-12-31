"use strict";
// Was it a poor choice or bad luck? Goes back to one decision of a recorded battle and plays it on
// from there many times with each option, with new luck. The network plays both sides from then on,
// so this says what an option is worth in its own hands, not against Kakuna.
//
//   OU_NET=NET.pt node pokemon/ou/again.js SHOWDOWN_DIR ROWS.jsonl TIMES BATTLE:DECISION:COMMAND[,COMMAND...] ...
//
// ROWS is written by `versus --trace`. BATTLE is the second number of its job. Try number i has the
// same luck for every option until the battles part. Prints one line of JSON for each option.
const fs = require("node:fs"), path = require("node:path");
const {ask, watcher} = require("./player");

const [showdown, file, times, ...spots] = process.argv.slice(2);
const {Battle} = require(path.join(path.resolve(showdown), "dist/sim"));
const TOGETHER = 48;

const rows = new Map(fs.readFileSync(file, "utf8").trim().split("\n").map(x => JSON.parse(x)).map(r => [r.job[1], r]));
const ids = ["p1", "p2"];
let made = 0;

function begin(row, decision, option, i) {
  const line = k => JSON.parse(row.input.find(x => x.startsWith(k)).slice(k.length));
  const b = new Battle({...line(">start "), p1: line(">player p1 "), p2: line(">player p2 ")});
  const past = ids.map(id => row.input.filter(x => x.startsWith(`>${id} `)).map(x => x.slice(4)));
  const me = Math.floor(row.job[1] / 2) % 2;  // as versus.py seats the network
  return {b, past, me, decision, option, i, name: String(made++), looks: ids.map((_, s) => watcher(2 * i + s)), at: row.decisions[decision].at, free: false};
}
// What each side that must choose now is asked, with the recorded choice while the past lasts.
function questions(g) {
  const {b} = g, asked = b.sides.map(s => s.activeRequest && !s.activeRequest.wait);
  // The moment itself: our choice is the option, and theirs is made anew.
  // It is found by the length of the log: a refused choice was recorded too, so counting our choices goes wrong.
  const now = !g.free && asked[g.me] && b.log.length === g.at;
  if (!g.free && b.log.length > g.at) throw Error(`battle ${g.name} went past the recorded moment`);
  if (now) b.resetRNG([1, 2, 3, 4].map(k => (g.i * 7919 + k * 104729) % 65536).join(","));
  const out = [];
  b.sides.forEach((s, k) => {
    if (!asked[k]) return;
    let force;
    if (now && k === g.me) force = g.option;
    else if (!now && !g.free) {
      force = g.past[k].shift();
      const place = /^switch (\d+)$/.exec(force);
      if (place) force = `switch ${s.pokemon[place[1] - 1].name}`;
    }
    out.push({side: k, q: {...g.looks[k](s), battle: g.name, sample: k !== g.me, ...(force && {force})}});
  });
  if (now) g.free = true;
  return out;
}
function run(todo) {
  const live = [], won = [];
  while (todo.length || live.length) {
    while (todo.length && live.length < TOGETHER) live.push(begin(...todo.shift()));
    const waiting = live.flatMap(g => questions(g).map(x => ({g, ...x})));
    let answers = ask(waiting.map(x => x.q));
    waiting.forEach((x, i) => {
      let r = answers[i];
      for (let tries = 0; ; tries++) {
        if (r.error || tries > 5) throw Error(`battle ${x.g.name}: ${r.error || "refused"}`);
        const s = x.g.b.sides[x.side];
        if (s.choose(r.choice)) break;
        // Showdown says that a Pokemon is trapped only once a switch is refused.
        r = ask([{...x.g.looks[x.side](s), battle: x.g.name, sample: x.side !== x.g.me}])[0];
      }
    });
    for (const g of new Set(waiting.map(x => x.g))) {
      g.b.commitChoices();
      if (!g.b.ended) continue;
      won.push({option: g.option, i: g.i, won: g.b.winner ? +(g.b.winner === ids[g.me]) : 0.5});
      ask(ids.map(seat => ({battle: g.name, seat, over: true})));
      g.b.destroy();
      live.splice(live.indexOf(g), 1);
    }
  }
  return won;
}
for (const spot of spots) {
  const [battle, decision, options] = spot.split(":"), row = rows.get(+battle);
  const at = row.decisions[+decision], names = options === "*" ? Object.keys(at.odds) : options.split(",");
  const won = run(names.flatMap(o => Array.from({length: +times}, (_, i) => [row, +decision, o, i])));
  for (const option of names) {
    const w = won.filter(x => x.option === option), mean = w.reduce((a, x) => a + x.won, 0) / w.length;
    console.log(JSON.stringify({battle: +battle, decision: +decision, turn: at.turn, said: at.win, option, chosen: option === at.choice,
      odds: at.odds[option], tries: w.sort((a, x) => a.i - x.i).map(x => x.won), won: +mean.toFixed(3), error: +(1.96 * Math.sqrt(mean * (1 - mean) / w.length)).toFixed(3)}));
  }
}
process.exit();

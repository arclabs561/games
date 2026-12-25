"use strict";
// Plays many battles between two rule players per request: worker.js SHOWDOWN CODE_DIR
const path = require("node:path"), code = process.argv[3];
const {Battle, Dex, Teams} = require(process.argv[2]);
require(path.join(code, "fast_events")).install(require(process.argv[2]));
const {load, player} = require("./view");
const OLD = {plan: () => require(path.join(code, "plan_player")).choose, estimate: () => require(path.join(code, "generation_policy")).choose,
  gen3: () => require(path.join(code, "tactical_retaliation")).choose};
const loaded = new Map();
function seat(name) {
  if (OLD[name]) return OLD[name]();
  // Tests compare a guarded program with the same file run without the guard.
  if (name.startsWith("raw:")) return require(name.slice(4)).choose;
  if (!loaded.has(name)) loaded.set(name, load(name));
  return player(loaded.get(name));
}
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
// The log both players may read. After "|split|" comes a private line, then the public one.
const open = log => log.filter((x, i) => x !== "|" && !x.startsWith("|t:|") && !x.startsWith("|split|") && !log[i - 1]?.startsWith("|split|"));
function named(side, pick) {
  const [kind, k] = (pick || "").split(" ");
  if (kind === "switch") return `switch to ${side.pokemon[k - 1].species.name}`;
  return kind === "move" ? side.active[0].moveSlots[k - 1]?.move || pick : pick;
}
function play(q, g, record) {
  const gen = Dex.mod(q.rules).gen, // The custom format is a debugging one, whose public log gives exact HP.
    format = {...Dex.formats.get(`gen${gen}customgame`), mod: q.rules, debug: false};
  const b = new Match({formatid: `gen${gen}customgame`, format, seed: g.seed,
    p1: {name: "p1", team: structuredClone(g.team)}, p2: {name: "p2", team: structuredClone(g.rival)}});
  const who = [seat(q.player), seat(q.against)];
  let slips = 0;
  const ask = i => {
    try { return who[i](b.sides[i]); } catch (e) { e.fault = i; throw e; }
  };
  try {
    let n = 0;
    while (!b.ended && b.turn <= q.turns) {
      if (n++ > 4 * q.turns + 100) throw Error("Too many requests");
      const waiting = b.sides.map(s => s.activeRequest && !s.activeRequest.wait);
      const picks = [0, 1].map(i => waiting[i] ? ask(i) : null);
      for (let i = 0; i < 2; i++) {
        let tries = 0;
        while (picks[i] && !b.sides[i].choose(picks[i])) {
          if (tries++ > 5) throw Error(`${picks[i]}: ${b.sides[i].choice.error}`);
          picks[i] = ask(i);
          if (tries > 3) { picks[i] = "default"; slips += i === 0; }
        }
      }
      if (record && picks[0]) record.push({turn: b.turn, pick: named(b.sides[0], picks[0]), at: open(b.log).length});
      b.commitChoices();
    }
    return [b.winner === "p1" ? 1 : b.winner === "p2" ? 0 : 0.5, b.turn, slips];
  } finally { if (record) record.log = open(b.log); b.destroy(); }
}
function generated(q) {
  // Three members of a public random-battle team, as in the climbs.
  const gen = Dex.mod(q.rules).gen;
  return q.seeds.map(seed => Teams.getGenerator(`gen${gen}randombattle`, seed).getTeam().slice(0, q.size || 3).map(m => ({...m, name: "", level: q.size === 6 ? m.level : 50, plainPP: true, nature: m.nature || "Serious"})));
}
// Where a program and its parent first act differently in the same battle, and what came of it.
function trace(q) {
  return q.games.map(g => {
    const [mine, old] = [q.player, q.parent].map(player => {
      const record = [], result = play({...q, player}, g, record);
      return {record, won: result[0]};
    });
    const n = mine.record.findIndex((x, i) => x.pick !== old.record[i]?.pick);
    if (n < 0) return null;
    const after = r => r.record.log.slice(r.record[n]?.at, r.record[n + 3]?.at);
    return {turn: mine.record[n].turn, before: mine.record.log.slice(0, mine.record[n].at), child: mine.record[n].pick, parent: old.record[n]?.pick,
      childAfter: after(mine), parentAfter: after(old), childWon: mine.won, parentWon: old.won};
  });
}
const jobs = {trace, match: q => q.games.map(g => play(q, g)), generated};
require("node:readline").createInterface({input: process.stdin}).on("line", line => {
  let out;
  const q = JSON.parse(line), start = process.cpuUsage();
  try { out = {ok: jobs[q.job](q)}; } catch (e) { out = {error: String(e.message).split("\n")[0], fault: e.fault}; }
  const c = process.cpuUsage(start);
  process.stdout.write(JSON.stringify({...out, cpu: (c.user + c.system) / 1e6}) + "\n");
});

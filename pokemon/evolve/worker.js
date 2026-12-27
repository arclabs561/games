"use strict";
// Plays many battles between two rule players per request: worker.js SHOWDOWN CODE_DIR
const path = require("node:path"), code = process.argv[3];
const {Battle, Dex} = require(process.argv[2]);
require(path.join(code, "fast_events")).install(require(process.argv[2]));
const {load, player, OLD} = require("./view");
const loaded = new Map();
// One compile per file and request.
function compiled(file) {
  if (!loaded.has(file)) loaded.set(file, load(file));
  return loaded.get(file);
}
function seat(name) {
  if (OLD[name]) return require(OLD[name]).choose;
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
function play(q, g) {
  const gen = Dex.mod(q.rules).gen, // The custom format is a debugging one, whose public log gives exact HP.
    format = {...Dex.formats.get(`gen${gen}customgame`), mod: q.rules, debug: false};
  const b = new Match({formatid: `gen${gen}customgame`, format, seed: g.seed,
    p1: {name: "p1", team: structuredClone(g.team)}, p2: {name: "p2", team: structuredClone(g.rival)}});
  // Whatever goes wrong inside a program, even while it loads, is that program's fault.
  const blame = (i, what) => { try { return what(); } catch (e) { e.fault = i; throw e; } };
  const who = q.seats || [blame(0, () => q.spy ? player(() => ({act: q.spy})) : seat(q.player)), blame(1, () => seat(q.against))];
  const old = [q.player, q.against].map(name => Boolean(OLD[name]));
  let slips = 0;
  const ask = i => { const command = blame(i, () => who[i](b.sides[i])); q.watch?.chose(i, b.sides[i], who[i]); return command; };
  try {
    let n = 0;
    while (!b.ended && b.turn <= q.turns) {
      if (n++ > 4 * q.turns + 100) throw Error("Too many requests");
      q.watch?.saw(b);
      const waiting = b.sides.map(s => s.activeRequest && !s.activeRequest.wait);
      const picks = [0, 1].map(i => waiting[i] ? ask(i) : null);
      for (let i = 0; i < 2; i++) {
        let tries = 0;
        while (picks[i] && !b.sides[i].choose(picks[i])) {
          if (tries++ > 5) throw Error(`${picks[i]}: ${b.sides[i].choice.error}`);
          picks[i] = ask(i);
          if (tries > 3 && !old[i]) blame(i, () => { throw Error(`Illegal command ${picks[i]}: ${b.sides[i].choice.error}`); });
          if (tries > 3) { picks[i] = "default"; slips += i === 0; }
        }
      }
      b.commitChoices();
    }
    q.watch?.saw(b);
    // The last number is the health p1 has left minus p2's, in full teams. It tells more than the winner does.
    const left = s => s.pokemon.reduce((sum, p) => sum + p.hp / p.maxhp, 0) / s.pokemon.length;
    return [b.winner === "p1" ? 1 : b.winner === "p2" ? 0 : 0.5, b.turn, slips, left(b.sides[0]) - left(b.sides[1])];
  } finally { b.destroy(); }
}
// Positions one general player meets, battle by battle, so that children can be compared without playing.
function states(q) {
  const fresh = load(q.player);
  return q.games.map(g => {
    const act = fresh().act, notes = {}, met = [];
    play({...q, player: "general", spy: s => { met.push(structuredClone(s)); return act(s, notes); }}, g);
    return met;
  });
}
// What each player chooses in recorded positions. A crash or an impossible choice is reported instead.
function choices(q) {
  const met = JSON.parse(require("node:fs").readFileSync(q.states, "utf8"));
  return q.players.map(file => {
    try {
      const fresh = load(file);
      return met.flatMap(battle => {
        const act = fresh().act, notes = {};
        return battle.map(s => {
          const k = act(structuredClone(s), notes);
          if (!s.actions[k]) throw Error("No such action: " + k);
          return k;
        });
      });
    } catch (e) { return String(e.message).split("\n")[0]; }
  });
}
// Which battles each child would change, found by asking it along while its parent plays: the first choice where they
// differ and the situation there. `keep` adds the position itself and both choices.
function forks(q) {
  // Plain facts about a position, and what kind of action was chosen, so that many positions can be added up.
  const kind = a => a.kind === "switch" ? "switch" : a.attack ? "attack" : a.heal ? "heal" : Object.values(a.myStats).some(x => x > 0) ? "boost" : "use another move";
  const facts = s => {
    const me = s.mine[s.active], foe = s.foes[s.foeActive], total = list => list.reduce((x, p) => x + p.hp, 0), lead = total(s.mine) - total(s.foes) - s.unseen;
    const lethal = list => list.some(x => x.attack && x.works && x.knockout * x.accuracy > 0.5);
    return {kill: !s.forced && lethal(s.actions), danger: !s.forced && lethal(s.foeMoves), first: !s.forced && s.faster[s.active][s.foeActive] === 1, ahead: lead > 0.25, behind: lead < -0.25,
      weak: !s.forced && me.hp < 1 / 3, boosted: Boolean(foe) && !foe.fainted && Object.values(foe.stats).some(x => x > 0), late: s.mine.filter(p => !p.fainted).length < 3};
  };
  const parent = load(q.player), late = q.children.map(file => { try { return compiled(file); } catch (e) { return e; } });
  const errors = late.map(x => x instanceof Error ? x.message : null);
  const games = q.games.map(g => {
    const act = parent().act, notes = {}, out = q.children.map(() => null); let n = 0;
    const shadows = late.map((fresh, i) => errors[i] ? null : {act: fresh().act, notes: {}});
    const fail = (i, e) => { errors[i] ||= String(e.message).split("\n")[0]; shadows[i] = null; };
    play({...q, player: "general", spy: s => {
      const seen = shadows.map(c => c && copy(s)), k = act(s, notes);
      shadows.forEach((c, i) => {
        if (!c) return;
        try { const own = c.act(seen[i], c.notes); if (own !== k) { out[i] = {at: n, did: [own, k].map(x => s.actions[x] ? kind(s.actions[x]) : "nothing"), state: facts(s), ...q.keep && {seen: seen[i], picks: [own, k]}}; shadows[i] = null; } } catch (e) { fail(i, e); }
      });
      n++;
      return k;
    }}, g);
    return {forks: out};
  });
  return {games, errors};
}
// The state holds plain data only, each object in one place, so this gives what structuredClone gives, sooner.
function copy(x) {
  if (x === null || typeof x !== "object") return x;
  if (Array.isArray(x)) return x.map(copy);
  const out = {};
  for (const k in x) out[k] = copy(x[k]);
  return out;
}
// Copies of one player in one battle. The first one not yet settled plays, and the others are asked along.
// A copy that agrees all the way through would have played the same battle, so it takes that result.
function family(q) {
  const line = e => String(e.message).split("\n")[0];
  const late = q.children.map(file => { try { return compiled(file); } catch (e) { return e; } });
  return {games: q.games.map(g => {
    const out = q.children.map((_, i) => late[i] instanceof Error ? {error: late[i].message} : null);
    let left = q.children.map((_, i) => i).filter(i => !out[i]);
    while (left.length) {
      const [lead, ...rest] = left, act = late[lead]().act, notes = {};
      let shadows = rest.map(i => ({i})), own;
      try {
        // The lead is loaded as a player of its own, so that it can lead a battle.
        own = play({...q, player: "general", spy: s => {
          const seen = shadows.map(() => copy(s)), k = act(s, notes);
          shadows = shadows.filter((c, n) => {
            try {
              if (!c.act) { c.act = late[c.i]().act; c.notes = {}; }
              return c.act(seen[n], c.notes) === k;
            } catch (e) { out[c.i] = {error: line(e)}; return false; }
          });
          return k;
        }}, g);
        out[lead] = {ok: own};
        for (const c of shadows) out[c.i] = {ok: own};
      } catch (e) {
        if (e.fault === 1) throw e;
        out[lead] = {error: line(e)};
      }
      left = left.filter(i => !out[i]);
    }
    return out;
  })};
}
const {trace} = require("./trace");
const jobs = {family, forks, states, choices, trace: q => q.games.map(g => trace(q, g, play)), match: q => q.games.map(g => play(q, g))};
require("node:readline").createInterface({input: process.stdin}).on("line", line => {
  let out;
  const q = JSON.parse(line), start = process.cpuUsage();
  // A process now serves many batches, and a file may have been rewritten since the last one.
  loaded.clear();
  try { out = {ok: jobs[q.job](q)}; } catch (e) { out = {error: String(e.message).split("\n")[0], fault: e.fault}; }
  const c = process.cpuUsage(start);
  process.stdout.write(JSON.stringify({...out, cpu: (c.user + c.system) / 1e6}) + "\n");
});

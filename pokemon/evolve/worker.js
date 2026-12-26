"use strict";
// Plays many battles between two rule players per request: worker.js SHOWDOWN CODE_DIR
const path = require("node:path"), code = process.argv[3];
const {Battle, Dex, Teams} = require(process.argv[2]);
require(path.join(code, "fast_events")).install(require(process.argv[2]));
const {load, player} = require("./view");
const {ahead} = require("./ahead");
const OLD = {plan: () => require(path.join(code, "plan_player")).choose, estimate: () => require(path.join(code, "generation_policy")).choose,
  gen3: () => require(path.join(code, "tactical_retaliation")).choose};
const loaded = new Map();
// One compile per file and process. A process serves one batch of requests, within which no file changes.
function compiled(file) {
  if (!loaded.has(file)) loaded.set(file, load(file));
  return loaded.get(file);
}
function seat(name) {
  if (OLD[name]) return OLD[name]();
  // Tests compare a guarded program with the same file run without the guard.
  if (name.startsWith("raw:")) return require(name.slice(4)).choose;
  if (!loaded.has(name)) loaded.set(name, load(name));
  return player(loaded.get(name));
}
// The same program, looking ahead. `library` names the players it takes the opponent for, and "" is the program itself.
function looking(q, g) {
  const seed = g.seed.reduce((n, x) => (Math.imul(n, 31) + x) >>> 0, 7);
  return ahead(Battle, compiled(q.player), {...q.ahead, seed, library: (q.ahead.library || [""]).map(name => () => seat(name || q.player))});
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
  // Whatever goes wrong inside a program, even while it loads, is that program's fault.
  const blame = (i, what) => { try { return what(); } catch (e) { e.fault = i; throw e; } };
  const who = [blame(0, () => q.spy ? player(() => ({act: q.spy})) : q.ahead ? looking(q, g) : seat(q.player)), blame(1, () => seat(q.against))];
  const old = [q.player, q.against].map(name => Boolean(OLD[name]));
  let slips = 0;
  const ask = i => blame(i, () => who[i](b.sides[i]));
  try {
    let n = 0;
    while (!b.ended && b.turn <= q.turns) {
      if (n++ > 4 * q.turns + 100) throw Error("Too many requests");
      const waiting = b.sides.map(s => s.activeRequest && !s.activeRequest.wait);
      q.before?.(b, waiting);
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
      if (record && picks[0]) record.push({turn: b.turn, pick: named(b.sides[0], picks[0]), at: open(b.log).length});
      b.commitChoices();
    }
    // The last number is the health p1 has left minus p2's, in full teams. It tells more than the winner does.
    const left = s => s.pokemon.reduce((sum, p) => sum + p.hp / p.maxhp, 0) / s.pokemon.length;
    return [b.winner === "p1" ? 1 : b.winner === "p2" ? 0 : 0.5, b.turn, slips, left(b.sides[0]) - left(b.sides[1]), ...who[0].tally ? [who[0].tally] : []];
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
// Does a general player choose the same thing when its moves and its bench are listed in another order?
function shuffled(q) {
  const fresh = load(q.player), out = {asked: 0, moved: 0};
  const flip = n => [...Array(n).keys()].reverse();
  for (const g of q.games) {
    const act = fresh().act, notes = {};
    const other = fresh().act, notes2 = {};
    const spy = s => {
      const k = act(s, notes), mine = flip(s.mine.length), at = i => mine.indexOf(i), list = flip(s.actions.length);
      const t = structuredClone({...s, active: at(s.active), mine: mine.map(i => s.mine[i]), give: mine.map(i => s.give[i]), take: mine.map(i => s.take[i]),
        faster: mine.map(i => s.faster[i]), actions: list.map(i => s.actions[i].kind === "switch" ? {...s.actions[i], to: at(s.actions[i].to)} : s.actions[i])});
      const back = list[other(t, notes2)];
      out.asked++;
      // Two actions described alike are the same choice.
      if (back !== k && JSON.stringify(s.actions[back]) !== JSON.stringify(s.actions[k])) out.moved++;
      return k;
    };
    play({...q, player: "general", spy}, g);
  }
  return out;
}
// Every field a general player asks for, with whether it was ever there. A misspelt field gives undefined, which turns
// scores into NaN without an error, so the check compares these over many battles.
function fields(q) {
  const fresh = load(q.player), seen = {}, wrapped = new WeakMap();
  const watched = (x, place) => {
    if (x === null || typeof x !== "object") return x;
    if (!wrapped.has(x)) wrapped.set(x, new Proxy(x, {get(o, k) {
      if (typeof k === "symbol" || k === "toJSON" || k in Object.prototype || (Array.isArray(o) && k in Array.prototype)) return o[k];
      const spot = place + (/^\d+$/.test(k) ? "[i]" : "." + k);
      seen[spot] ||= k in o;
      return watched(o[k], spot);
    }}));
    return wrapped.get(x);
  };
  const bad = (x, place) => {
    if (typeof x === "number" && !Number.isFinite(x)) throw Error("The rulebook gave a number that is not finite at " + place);
    if (x && typeof x === "object") for (const k in x) bad(x[k], place + "." + k);
  };
  for (const g of q.games) {
    const act = fresh().act, notes = {};
    play({...q, player: "general", spy: s => { bad(s, "state"); return act(watched(s, "state"), notes); }}, g);
  }
  return seen;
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
// How much each child gains over its parent, scored from the first choice where they differ. Until that choice the two
// battles are the same battle, so it is played once. From there each plays on as itself, with the same few new seeds.
// `skip` leaves out seeds that an earlier request used. With no samples, it only tells which battles a child changes.
// `keep` adds the position itself and both choices.
function forks(q) {
  // Plain facts about a position, and what kind of action was chosen, so that many positions can be added up.
  const kind = a => a.kind === "switch" ? "switch" : a.attack ? "attack" : a.heal ? "heal" : Object.values(a.myStats).some(x => x > 0) ? "boost" : "use another move";
  const facts = s => {
    const me = s.mine[s.active], foe = s.foes[s.foeActive], total = list => list.reduce((x, p) => x + p.hp, 0), lead = total(s.mine) - total(s.foes) - s.unseen;
    const lethal = list => list.some(x => x.attack && x.works && x.knockout * x.accuracy > 0.5);
    return {forced: s.forced, kill: !s.forced && lethal(s.actions), danger: !s.forced && lethal(s.foeMoves), first: !s.forced && s.faster[s.active][s.foeActive] === 1, ahead: lead > 0.25, behind: lead < -0.25,
      weak: !s.forced && me.hp < 1 / 3, boosted: Boolean(foe) && !foe.fainted && Object.values(foe.stats).some(x => x > 0), late: s.mine.filter(p => !p.fainted).length < 3};
  };
  const parent = load(q.player), late = q.children.map(file => { try { return compiled(file); } catch (e) { return e; } });
  const errors = late.map(x => x instanceof Error ? x.message : null);
  const run = (g, fresh, at, seed) => {
    const act = fresh().act, notes = {}; let n = 0;
    return play({...q, player: "general", spy: s => (n++, act(s, notes)),
      before: (b, waiting) => { if (waiting[0] && n === at) b.resetRNG(seed); }}, g)[0];
  };
  const games = q.games.map((g, x) => {
    const act = parent().act, notes = {}, out = q.children.map(() => null); let n = 0;
    const shadows = late.map((fresh, i) => errors[i] ? null : {act: fresh().act, notes: {}});
    const fail = (i, e) => { errors[i] ||= String(e.message).split("\n")[0]; shadows[i] = null; };
    const won = play({...q, player: "general", spy: s => {
      const seen = shadows.map(c => c && copy(s)), k = act(s, notes);
      shadows.forEach((c, i) => {
        if (!c) return;
        try { const own = c.act(seen[i], c.notes); if (own !== k) { out[i] = {at: n, did: [own, k].map(x => s.actions[x] ? kind(s.actions[x]) : "nothing"), state: facts(s), ...q.keep && {seen: seen[i], picks: [own, k]}}; shadows[i] = null; } } catch (e) { fail(i, e); }
      });
      n++;
      return k;
    }}, g)[0];
    const usual = new Map(), seeds = at => Array.from({length: q.samples}, (_, i) => [g.seed[0] ^ (x + 1), g.seed[1] ^ ((q.skip || 0) + i + 1), g.seed[2] ^ (at + 1), g.seed[3]]);
    out.forEach((o, i) => {
      if (!o || errors[i]) return;
      if (!usual.has(o.at)) usual.set(o.at, seeds(o.at).map(seed => run(g, parent, o.at, seed)));
      try { o.child = seeds(o.at).map(seed => run(g, late[i], o.at, seed)); o.parent = usual.get(o.at); } catch (e) { fail(i, e); }
    });
    return {won, choices: n, forks: out};
  });
  return {games, errors};
}
// What each choice is worth in some positions of a general player's battles. From the true position the battle goes on
// with that choice and then with the player itself, with the same new luck for every choice. The player's own choice is
// replayed like the others, and each advantage is over it: the gap in health left, in full teams, once per new luck.
// The positions come back too, up to the last one asked about, so that `choices` can say what another program picks.
function table(q) {
  const fresh = load(q.player);
  return q.games.map(g => {
    const met = [], own = [];
    // Plays the battle. At the choice number `at` the luck changes to `seed` and the player takes `option`.
    const run = (at, option, seed) => {
      const act = fresh().act, notes = {}; let n = 0;
      return play({...q, player: "general", spy: s => {
        if (at === undefined) met.push(copy(s));
        const k = act(s, notes);
        if (at === undefined) own.push(k);
        return n++ === at ? option : k;
      }, before: (b, waiting) => { if (waiting[0] && n === at) b.resetRNG(seed); }}, g)[3];
    };
    run();
    // A sample of the choices with more than one option, each as likely as any other.
    let state = g.pick >>> 0;
    const draw = () => (state = (Math.imul(1664525, state) + 1013904223) >>> 0) / 4294967296;
    const open = met.map((s, at) => at).filter(at => met[at].actions.length > 1);
    const some = open.map(at => [draw(), at]).sort((a, b) => a[0] - b[0]).slice(0, q.positions).map(x => x[1]).sort((a, b) => a - b);
    const rows = some.map(at => {
      const seeds = Array.from({length: q.repeats}, (_, r) => [g.seed[0] ^ 0x5a5a, g.seed[1] ^ (r + 1), g.seed[2] ^ (at + 1), g.seed[3] ^ (q.seed & 65535)]);
      const value = met[at].actions.map((_, option) => seeds.map(seed => run(at, option, seed)));
      return {at, own: own[at], weight: open.length / some.length, advantage: value.map(v => v.map((x, r) => x - value[own[at]][r]))};
    });
    return {met: met.slice(0, some.length ? some[some.length - 1] + 1 : 0), rows};
  });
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
const jobs = {table, family, forks, trace, shuffled, fields, states, choices, match: q => q.games.map(g => play(q, g)), generated};
require("node:readline").createInterface({input: process.stdin}).on("line", line => {
  let out;
  const q = JSON.parse(line), start = process.cpuUsage();
  // A process now serves many batches, and a file may have been rewritten since the last one.
  loaded.clear();
  try { out = {ok: jobs[q.job](q)}; } catch (e) { out = {error: String(e.message).split("\n")[0], fault: e.fault}; }
  const c = process.cpuUsage(start);
  process.stdout.write(JSON.stringify({...out, cpu: (c.user + c.system) / 1e6}) + "\n");
});

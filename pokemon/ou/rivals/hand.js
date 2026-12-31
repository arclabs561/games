"use strict";
// A hand-written Gen 3 OU player. Each turn it plays every one of its actions against every likely answer for one turn,
// scores the positions that follow, and settles on a mix that the answer cannot exploit much (a few rounds of smoothed
// best replies). It sees only what rulebook.js tells a fair player. A style is a set of weights.
//
//   make({...weights}) gives act(state, notes): the place in state.actions of its choice.

const BASE = {
  alive: 0.55, hp: 0.45, // what a Pokemon is worth, and how much of that is its health
  sleep: 0.33, freeze: 0.4, paralysis: 0.16, burn: 0.14, badPoison: 0.2, poison: 0.1, // taken off for a status
  duel: 0.38, // the race between the two in front
  cover: 0.7, // having an answer to each of the opponent's Pokemon
  spikes: 0.045, // a layer, for each Pokemon still to come in
  seed: 0.12, decoy: 0.12, screen: 0.08, trap: 0.1,
  stay: 0.02, // against switching for nothing
  leave: 0.22, // how readily the opponent is thought to switch, before its habits are known
  sharp: 0.07, // the smoothing: small is close to pure best replies
  safe: 0.15, // weight of the worst likely answer beside the average one
  draw: 0.15, // how much of the mix is really drawn; 0 always takes the best action
  boom: 0.0, // extra worth of a move that spends its user
};
const STYLES = {
  even: {},
  // Wins by waiting: poison, Spikes, healing, and never without an answer.
  wall: {cover: 1.0, duel: 0.25, badPoison: 0.32, spikes: 0.075, seed: 0.18, hp: 0.6, alive: 0.5, safe: 0.35, draw: 0.1},
  // Trades Pokemon and boosts early.
  storm: {duel: 0.6, cover: 0.45, alive: 0.65, hp: 0.3, stay: 0.06, safe: 0.0, boom: 0.12, draw: 0.3},
  // Expects switches and plays for them.
  hunter: {leave: 0.45, duel: 0.4, trap: 0.3, safe: 0.0, sharp: 0.05, draw: 0.5},
  // What tune.js made of `even` in 25 minutes on 8 processors: 68% against the simple bot and the four above, from 53%.
  tuned: {
    alive: 0.475, hp: 0.921, sleep: 0.493, freeze: 0.295, paralysis: 0.654, burn: 0.104, badPoison: 0.567, poison: 0.199, duel: 0.21, cover: 0.592,
    spikes: 0.096, seed: 0.153, decoy: 0.074, screen: 0.058, trap: 0.113, stay: 0.016, leave: 0.172, sharp: 0.156, safe: 0.144, draw: 0.145,
  },
};

const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const step = n => (n >= 0 ? (2 + n) / 2 : 2 / (2 - n));
const grounded = p => !p.types.includes("Flying");

// How a race ends if both only attack: above 0 if ours falls later. `fast` is 1 if ours moves first.
function race(give, take, ours, theirs, fast) {
  const us = give > 0.01 ? Math.min(12, Math.ceil(theirs / give - 0.05)) : 12, them = take > 0.01 ? Math.min(12, Math.ceil(ours / take - 0.05)) : 12;
  return Math.tanh((them - us + (fast - 0.5)) / 2.5);
}

function make(style = {}, effect = () => 1) {
  const w = {...BASE, ...style};
  const ill = (p, status) => status === "none" ? 0 : w[status] * (status === "sleep" && p.selfSleep ? 0.6 : 1);
  const one = (p, hp, status) => hp <= 0 ? 0 : w.alive + w.hp * hp - ill(p, status) * (0.5 + 0.5 * hp);

  // Worth of a position. `s` holds what a turn can change; everything else is read from `z`, the state.
  function worth(z, s) {
    let v = 0;
    z.mine.forEach((p, i) => { v += one(p, s.mh[i], s.ms[i]); });
    z.foes.forEach((p, j) => { v -= one(p, s.fh[j], s.fs[j]); });
    v -= z.unseen * (w.alive + w.hp);
    const waiting = (list, h, front) => list.reduce((n, p, i) => n + (h[i] > 0 && i !== front && grounded(p) ? 1 : 0), 0);
    v += w.spikes * (s.fz * (waiting(z.foes, s.fh, s.fa) + 0.8 * z.unseen) - s.mz * waiting(z.mine, s.mh, s.ma));
    const slow = (status, x) => status === "paralysis" ? 0 : x;
    if (s.ma >= 0 && s.mh[s.ma] > 0 && s.fa >= 0 && s.fh[s.fa] > 0) {
      const give = z.give[s.ma][s.fa] * s.mp, take = z.take[s.ma][s.fa] * s.fp, fast = s.quick ?? slow(s.ms[s.ma], z.faster[s.ma][s.fa]);
      v += w.duel * race(give, take, s.mh[s.ma], s.fh[s.fa], s.fs[s.fa] === "paralysis" ? 1 : fast);
    }
    let n = 0, sum = 0;
    z.foes.forEach((p, j) => {
      if (s.fh[j] <= 0) return;
      let best = -1;
      z.mine.forEach((q, i) => {
        if (s.mh[i] <= 0) return;
        best = Math.max(best, race(z.give[i][j] * (i === s.ma ? s.mp : 1), z.take[i][j] * (j === s.fa ? s.fp : 1), s.mh[i], s.fh[j], z.faster[i][j]) - (s.ms[i] === "sleep" ? 0.7 : 0));
      });
      n++; sum += best;
    });
    if (n) v += w.cover * sum / n;
    return v + s.extra;
  }

  // What a move does to one target, as chances: [chance, damage, whether it lands].
  function blows(a, damage, left) {
    if (!a.attack || damage <= 0) return [[1, 0, true]];
    const hits = clamp(a.accuracy ?? 1, 0, 1), falls = damage >= left ? clamp((damage / left - 0.92) / 0.14, 0, 1) : damage * 1.08 >= left ? 0.3 : 0.06 * (damage * 2 >= left ? 1 : 0);
    const out = [];
    if (hits * falls > 0.01) out.push([hits * falls, left, true]);
    if (hits * (1 - falls) > 0.01) out.push([hits * (1 - falls), Math.min(damage, left * 0.98), true]);
    if (hits < 0.99) out.push([1 - hits, 0, false]);
    return out;
  }

  // Everything but damage. `us` says who moves. Returns what it adds, seen from our side.
  function side(z, s, a, us, lands, wait) {
    if (!lands || a.works === false) return;
    const sign = us ? 1 : -1, h = us ? s.mh : s.fh, st = us ? s.ms : s.fs, me = us ? s.ma : s.fa, oh = us ? s.fh : s.mh, os = us ? s.fs : s.ms, it = us ? s.fa : s.ma;
    if (a.heal) h[me] = Math.min(1, h[me] + a.heal);
    if (a.healsLater) s.extra += sign * w.hp * 0.35 * (1 - h[me] * 0.8);
    if (a.sleepsUser) st[me] = "sleep";
    if (a.cost && !a.spendsUser) h[me] = Math.max(0.01, h[me] - a.cost);
    if (a.curesSelf) st[me] = "none";
    if (a.curesTeam) st.forEach((x, k) => { if (h[k] > 0) st[k] = "none"; });
    const target = us ? z.foes[it] : z.mine[it], hidden = (us ? z.foes[it] : z.mine[it])?.decoy && !wait;
    if (oh[it] > 0 && !hidden) {
      if (a.inflicts !== "none" && a.inflicts !== "confusion" && os[it] === "none") {
        const p = a.inflictChance * (a.attack ? 1 : a.accuracy ?? 1);
        if (p > 0.6) os[it] = a.inflicts; else s.extra += sign * p * w[a.inflicts] * 0.8;
        if (p > 0.6 && p < 0.99) s.extra -= sign * (1 - p) * w[a.inflicts];
      }
      if (a.inflicts === "confusion") s.extra += sign * 0.09 * a.inflictChance;
      if (a.wear) s.extra += sign * (a.wearHeals ? w.seed : 0.05) * oh[it];
      if (a.sleepsLater) s.extra += sign * 0.1;
      if (a.trapsFoe) s.extra += sign * w.trap;
      if (a.forcesOut) {
        const up = Object.values(target.stats || {}).reduce((n, x) => n + Math.max(0, x), 0);
        s.extra += sign * (0.05 * up + (us ? s.fz : s.mz) * 0.05);
      }
    }
    const mult = (stats, up) => up.reduce((x, k) => x * (stats[k] ? step(clamp(stats[k], -3, 3)) : 1), 1);
    if (a.myStats && Object.keys(a.myStats).length) {
      const p = a.attack ? a.statChance : 1, both = k => mult(a.myStats, k);
      const force = 1 + p * (Math.sqrt(both(["attack"]) * both(["specialAttack"])) ** (a.myStats.attack && a.myStats.specialAttack ? 1 : 2) - 1), guard = 1 + p * (Math.sqrt(both(["defense"]) * both(["specialDefense"])) - 1);
      if (us) { s.mp *= force; s.fp /= guard; if ((a.myStats.speed || 0) > 0) s.quick = 1; } else { s.fp *= force; s.mp /= guard; if ((a.myStats.speed || 0) > 0) s.quick = 0; }
    }
    if (a.foeStats && Object.keys(a.foeStats).length) {
      const p = a.attack ? a.statChance : 1, less = 1 + p * (mult(a.foeStats, ["attack", "specialAttack"]) - 1), open = 1 + p * (mult(a.foeStats, ["defense", "specialDefense"]) - 1);
      if (us) { s.fp *= less; s.mp /= open; } else { s.mp *= less; s.fp /= open; }
    }
    if (a.hazard) { if (us) s.fz = Math.min(3, s.fz + 1); else s.mz = Math.min(3, s.mz + 1); }
    if (a.clearsHazard) { if (us) s.mz = 0; else s.fz = 0; }
    if (a.decoy && h[me] > 0.26) s.extra += sign * w.decoy * ((us ? z.take : z.give)[s.ma]?.[s.fa] < 0.25 ? 2 : 1);
    if (a.screen !== "none") s.extra += sign * w.screen;
    if (a.spendsUser) { h[me] = 0; s.extra += sign * w.boom; }
  }

  // One turn: our action against theirs, as an average over who is first and what lands.
  function turn(z, a, b) {
    const start = {mh: z.mine.map(p => p.fainted ? 0 : p.hp), ms: z.mine.map(p => p.status), fh: z.foes.map(p => p.fainted ? 0 : p.hp), fs: z.foes.map(p => p.status),
      ma: z.active, fa: z.foeActive, mz: z.myHazards, fz: z.foeHazards, mp: 1, fp: 1, extra: 0, quick: undefined};
    const cost = (p, layers) => layers && grounded(p) ? [0, 1 / 8, 1 / 6, 1 / 4][layers] : 0;
    if (a.kind === "switch") {
      // Stages stay behind: what the one in front had gained is gone.
      start.ma = a.to; start.extra -= w.stay; start.mh[a.to] = Math.max(0.01, start.mh[a.to] - cost(z.mine[a.to], z.myHazards));
      if (z.mine[z.active].selfSleep) start.extra += 0.02;
    }
    if (b.kind === "switch") { start.fa = b.to; start.fh[b.to] = Math.max(0.01, start.fh[b.to] - cost(z.foes[b.to], z.foeHazards)); }
    const stays = b.kind !== "switch", home = a.kind !== "switch";
    const mine = home ? {...a, damage: stays ? a.damage : a.against?.[b.to] ?? a.damage, works: a.works || (!stays && a.attack)} : null;
    const theirs = stays ? {...b, damage: home ? b.damage : other(z, b, a.to)} : null;
    if (mine?.catchesLeaver && !stays) mine.damage = Math.max(mine.damage, 2 * a.damage);
    const canAct = p => p.status === "sleep" ? (p.sleepTurns >= 2 ? 0.5 : 0.15) : p.status === "freeze" ? 0.2 : p.status === "paralysis" ? 0.75 : 1;
    const ours = z.mine[z.active], foe = z.foes[z.foeActive];
    let first = !mine || !theirs ? 1 : mine.priority !== theirs.priority ? +(mine.priority > theirs.priority) : z.faster[z.active][z.foeActive];
    let sum = 0;
    for (const [order, chance] of first === 0.5 ? [[1, 0.5], [0, 0.5]] : [[first, 1]]) {
      const act = (s, us, p, next) => {
        const m = us ? mine : theirs, h = us ? s.mh : s.fh, me = us ? s.ma : s.fa, oh = us ? s.fh : s.mh, it = us ? s.fa : s.ma, blocked = (us ? theirs : mine)?.blocks && !(us ? theirs : mine).repeats;
        if (!m || h[me] <= 0) return next(s, p);
        const able = m.onlyAsleep ? 1 : canAct(us ? ours : foe);
        if (able < 1) next(copy(s), p * (1 - able));
        const target = us ? z.foes[it] : z.mine[it], shield = target.decoy && (us ? stays : home) && m.attack;
        const go = m.failsIfHit && (us ? theirs?.attack && theirs.damage > 0 && !ours.decoy : mine?.attack && mine.damage > 0 && !foe.decoy) ? 0 : 1;
        // A second Protect in a row fails half the time.
        if (m.blocks && m.repeats) next(copy(s), p * able * 0.5);
        const kept = m.blocks && m.repeats ? 0.5 : 1;
        for (const [q, d, lands] of blocked && (m.attack || m.inflicts !== "none") || !go ? [[1, 0, false]] : blows(m, m.damage * (m.waits || m.rests ? 0.6 : 1) * (us ? s.mp : s.fp), oh[it])) {
          const t = copy(s), dealt = shield ? 0 : d, to = us ? t.fh : t.mh;
          to[it] = Math.max(0, to[it] - dealt);
          if (shield && lands) t.extra += (us ? 1 : -1) * w.decoy * 0.7;
          side(z, t, m, us, lands, us ? !stays : !home);
          if (m.cost && m.attack && lands && !m.spendsUser) { const mh = us ? t.mh : t.fh; mh[me] = Math.max(0, mh[me]); }
          next(t, p * able * q * kept);
        }
      };
      const end = (s, p) => {
        // Poison, seeds and burns at the end of the turn.
        const tick = (h, k, x) => { if (h[k] > 0 && x) h[k] = clamp(h[k] - x, 0, 1); };
        tick(s.mh, s.ma, (z.mine[s.ma].wear || 0) - (z.mine[s.ma].regains || 0)); tick(s.fh, s.fa, (z.foes[s.fa].wear || 0) - (z.foes[s.fa].regains || 0));
        sum += p * worth(z, s);
      };
      act(start, order === 1, chance, (s, p) => act(s, order !== 1, p, end));
    }
    return sum;
  }
  const copy = s => ({...s, mh: [...s.mh], ms: [...s.ms], fh: [...s.fh], fs: [...s.fs]});
  // A foe's move on one of ours that comes in, from what it does to the one in front.
  function other(z, b, i) {
    if (!b.attack) return 0;
    const p = z.mine[z.active], q = z.mine[i], stat = b.physical ? "defense" : "specialDefense", now = effect(b.type, p.types), then = effect(b.type, q.types);
    if (!then) return 0;
    const top = z.take[i][z.foeActive] * 1.15;
    if (!now || !b.damage) return Math.min(top, b.power * then * 0.45);
    return Math.min(top, b.damage * then / now * (p.base[stat] + 0.35) / (q.base[stat] + 0.35) * (p.base.hp + 0.6) / (q.base.hp + 0.6));
  }
  function mixed(row, keep) { // smoothed best reply
    const top = Math.max(...row), x = row.map((v, k) => keep[k] * Math.exp((v - top) / w.sharp)), n = x.reduce((a, b) => a + b, 0) || 1;
    return x.map(v => v / n);
  }

  return function act(z, notes) {
    const A = z.actions;
    if (A.length === 1) return 0;
    if (z.forced) {
      let best = 0, top = -Infinity;
      A.forEach((a, k) => {
        const s = {mh: z.mine.map(p => p.fainted ? 0 : p.hp), ms: z.mine.map(p => p.status), fh: z.foes.map(p => p.fainted ? 0 : p.hp), fs: z.foes.map(p => p.status), ma: a.to, fa: z.foeActive, mz: z.myHazards, fz: z.foeHazards, mp: 1, fp: 1, extra: 0};
        if (z.myHazards && grounded(z.mine[a.to])) s.mh[a.to] = Math.max(0.01, s.mh[a.to] - [0, 1 / 8, 1 / 6, 1 / 4][z.myHazards]);
        const v = worth(z, s) + w.duel * 0.5 * (s.fh[s.fa] > 0 ? race(z.give[a.to][s.fa], z.take[a.to][s.fa], s.mh[a.to], s.fh[s.fa], z.faster[a.to][s.fa]) : 0);
        if (v > top) { top = v; best = k; }
      });
      return best;
    }
    // Their likely answers: moves seen or guessed, and leaving for one that was seen.
    const h = z.habits, seen = h.leaves + h.attacks + h.boosts + h.heals + h.other, leave = (h.leaves + 8 * w.leave) / (seen + 8);
    const B = [], prior = [];
    for (const m of z.foeMoves) if (m.works !== false) { B.push(m); prior.push(m.known ? 1 : 0.45); }
    if (!B.length) { B.push({kind: "move", attack: false, damage: 0, accuracy: 1, priority: 0, inflicts: "none", screen: "none", works: false, power: 0}); prior.push(1); }
    const share = prior.reduce((a, b) => a + b, 0), away = z.foes.map((p, j) => j).filter(j => j !== z.foeActive && !z.foes[j].fainted);
    prior.forEach((x, k) => { prior[k] = x / share * (away.length ? 1 - leave : 1); });
    for (const j of away) { B.push({kind: "switch", to: j}); prior.push(leave / away.length); }
    const V = A.map(a => a.kind === "move" && a.works === false && !a.attack ? null : B.map(b => turn(z, a, b)));
    const fine = V.map(row => row ? 1 : 0);
    if (!fine.some(Boolean)) return 0;
    let p = fine.map(x => x / fine.reduce((a, b) => a + b, 0)), q = prior;
    const mean = V.map(() => 0);
    for (let round = 0; round < 8; round++) {
      const back = B.map((_, k) => -V.reduce((n, row, i) => n + (row ? p[i] * row[k] : 0), 0));
      const reply = mixed(back, prior);
      q = q.map((x, k) => x + (reply[k] - x) / (round + 2));
      V.forEach((row, i) => { mean[i] = row ? (1 - w.safe) * row.reduce((n, v, k) => n + q[k] * v, 0) + w.safe * Math.min(...row.filter((_, k) => q[k] > 0.05)) : -1e9; });
      const next = mixed(mean, fine);
      p = p.map((x, i) => x + (next[i] - x) / (round + 2));
    }
    let best = 0; mean.forEach((v, i) => { if (v > mean[best]) best = i; });
    if (notes) notes.last = {values: mean, mix: p};
    if (z.luck >= w.draw) return best;
    let left = z.luck / w.draw; const real = mixed(mean, fine);
    for (let i = 0; i < real.length; i++) { left -= real[i]; if (left <= 0) return fine[i] ? i : best; }
    return best;
  };
}
// As versus.js wants a rival: STYLE in `env` names its weights, and WEIGHTS changes some of them.
function player({seed, env = process.env}) {
  const {Dex} = require(require("node:path").resolve(process.argv[2], "dist/sim")), gen3 = Dex.mod("gen3");
  const effect = (type, types) => gen3.getImmunity(type, types) ? 2 ** gen3.getEffectiveness(type, types) : 0;
  const act = make({...STYLES[env.STYLE || "even"], ...JSON.parse(env.WEIGHTS || "{}")}, effect);
  const {general} = require("../../evolve/rulebook");
  let x = (seed >>> 0) || 1, choose = null, battle = null;
  const draw = () => {
    x = (x + 0x6D2B79F5) >>> 0;
    let t = Math.imul(x ^ x >>> 15, 1 | x);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 2 ** 32;
  };
  return side => {
    if (side.battle !== battle) { battle = side.battle; choose = general(act, {}); }
    side.luck = draw();
    return choose(side) || "default";
  };
}
module.exports = {make, player, STYLES, BASE};

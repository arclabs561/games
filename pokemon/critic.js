"use strict";
// Judge a position: how likely is this side to win? Reads both teams in full, so it is only
// for battles whose hidden parts have been filled in with guesses, as the look-ahead player does.
const {damage, guess, physical} = require("./plan_player");
const STATUS = ["slp", "par", "brn", "frz"], HEAL = ["rest", "softboiled", "recover"];

function best(b, from, to) {
  // Largest average hit, with the real defense in place of plan_player's guess.
  let top = 0;
  for (const slot of from.moveSlots) {
    if (slot.pp <= 0) continue;
    const move = b.dex.moves.get(slot.id);
    if (move.category === "Status") continue;
    const d = physical(move, b.gen) ? "def" : "spd";
    const fixed = move.ohko || move.damage ? 1 : guess(to, d, b.gen) / to.getStat(d, true, true);
    top = Math.max(top, damage(b, from, to, move, true) * fixed * (move.accuracy === true ? 1 : move.accuracy / 100));
  }
  return top || (from.moveSlots.every(s => s.pp <= 0) ? from.maxhp / 20 : 0);
}
const speed = p => p.getStat("spe", false, true) * (p.status === "par" ? 0.25 : 1);
function features(b, side) {
  const foe = side.foe, me = side.active[0], it = foe.active[0], n = side.pokemon.length;
  const up = side.pokemon.filter(p => !p.fainted), down = foe.pokemon.filter(p => !p.fainted);
  const share = p => p.hp / p.maxhp;
  // Who wins a straight exchange of best hits, for every pair still standing.
  const race = (p, q) => {
    const hit = best(b, p, q), back = best(b, q, p);
    const need = hit ? Math.ceil(q.hp / hit) : 99, last = back ? Math.ceil(p.hp / back) : 99;
    return {hit: Math.min(1.5, hit / q.hp), win: need === 99 && last === 99 ? 0.5 : need < last || (need === last && speed(p) > speed(q)) ? 1 : 0,
      safe: back < p.maxhp * 0.25 ? 1 : 0};
  };
  const table = up.map(p => down.map(q => race(p, q)));
  const mean = xs => xs.length ? xs.reduce((a, x) => a + x, 0) / xs.length : 0;
  const all = table.flat(), i = up.indexOf(me), j = down.indexOf(it), now = i >= 0 && j >= 0 ? table[i][j] : {hit: 0, win: 0, safe: 0};
  const moves = p => p.moveSlots.filter(s => s.pp > 0).map(s => b.dex.moves.get(s.id));
  const heals = p => moves(p).some(m => m.heal || HEAL.includes(m.id)) ? 1 : 0;
  const boosts = p => moves(p).some(m => m.category === "Status" && m.boosts && m.target === "self") ? 1 : 0;
  const v = me.volatiles, c = side.sideConditions, stage = k => (me.boosts[k] || 0) / 6;
  return [
    up.length / n, mean(side.pokemon.map(share)), me.fainted ? 0 : share(me),
    ...STATUS.map(k => side.pokemon.filter(p => !p.fainted && p.status === k).length / n),
    side.pokemon.filter(p => !p.fainted && ["psn", "tox"].includes(p.status)).length / n,
    now.hit, now.win, now.safe, speed(me) > speed(it) ? 1 : 0,
    mean(all.map(x => x.hit)), mean(all.map(x => x.win)), mean(all.map(x => x.safe)),
    Math.max(0, ...table.map(r => mean(r.map(x => x.win)))),
    down.length ? mean(down.map((_, k) => Math.max(0, ...table.map(r => r[k].win)))) : 1,
    stage("atk"), stage("def"), stage("spa"), stage("spd"), stage("spe"),
    v.substitute ? 1 : 0, v.confusion ? 1 : 0, v.leechseed ? 1 : 0,
    c.reflect || c.lightscreen ? 1 : 0, (c.spikes?.layers || 0) / 3 + (c.stealthrock ? 1 : 0),
    me.fainted ? 0 : heals(me), mean(up.map(heals)), me.fainted ? 0 : boosts(me), mean(up.map(boosts)),
  ];
}
// score(mine, theirs) - score(theirs, mine), so swapping the sides always swaps the odds.
function odds(net, a, z) {
  const score = x => {
    const h = net.b1.map((b0, k) => { let s = b0; for (let i = 0; i < x.length; i++) s += net.w1[i][k] * x[i]; return Math.max(0, s); });
    return h.reduce((s, y, k) => s + y * net.w2[k], 0);
  };
  return 1 / (1 + Math.exp(score([...z, ...a]) - score([...a, ...z])));
}
const judge = net => (b, side) => odds(net, features(b, side), features(b, side.foe));
module.exports = {features, judge, odds};

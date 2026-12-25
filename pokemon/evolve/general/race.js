"use strict";
// Compares how many turns each side needs to win the duel in front, and scores every action by
// how it changes that race. It knows no move, Pokémon, item or ability by name.
const turns = (hp, hit) => (hit > 0 ? hp / hit : 99);
const ILL = {
  none: 0,
  burn: 0.35,
  paralysis: 0.35,
  sleep: 0.8,
  freeze: 0.8,
  poison: 0.25,
  badPoison: 0.45,
  confusion: 0.25,
};

function duel(s, i, j, entry) {
  // Positive when ours would win: turns the opponent survives less turns we survive.
  const me = s.mine[i],
    foe = s.foes[j];
  const kill = turns(foe.hp, s.give[i][j]),
    die = turns(Math.max(0, me.hp - entry), s.take[i][j]);
  return Math.max(-3, Math.min(3, Math.ceil(die) - Math.ceil(kill) + (s.faster[i][j] - 0.5)));
}
function act(s) {
  const i = s.active,
    j = s.foeActive;
  const value = s.actions.map((a) => {
    if (a.kind === "switch") {
      const entry = s.forced ? 0 : s.take[a.to][j] || 0,
        there = duel(s, a.to, j, entry) + 0.05 * (s.give[a.to][j] - s.take[a.to][j] + s.mine[a.to].hp);
      if (s.forced) return there;
      // Leaving gives up a turn, so it must improve the race clearly.
      return 0.32 * (there - duel(s, i, j, 0)) - 0.35 - 0.5 * entry;
    }
    const me = s.mine[i],
      foe = s.foes[j],
      hit = s.take[i][j],
      safe = hit < me.hp * 0.45;
    if (!a.works) return -1 + 0.0001 * a.uses;
    if (a.onlyAsleep) return me.status === "sleep" ? 0.9 : -1;
    if (me.status === "sleep" && !a.onlyAsleep) return -0.2 + 0.1 * a.damage;
    let v = a.accuracy * (1.4 * a.knockout + (1 - a.knockout) * Math.min(1, a.damage / Math.max(0.05, foe.hp)));
    if (a.waits || a.rests) v *= 0.55;
    if (a.priority > 0 && a.knockout > 0.5) v += 0.4;
    v -= 0.6 * a.cost * (a.spendsUser ? 1 : a.decoy ? 0.3 : 1);
    if (a.heal) v += 0.95 * Math.min(a.heal, 1 - me.hp) - (a.sleepsUser ? 0.25 + 0.6 * hit : 0.3 * hit);
    if (a.inflicts !== "none") v += ILL[a.inflicts] * a.inflictChance * a.accuracy * Math.min(1, foe.hp + 0.2);
    const up = (a.myStats.attack || 0) + (a.myStats.specialAttack || 0),
      have = Math.max(me.stats.attack || 0, me.stats.specialAttack || 0);
    if (up > 0 && a.statChance > 0.5) v += safe && have < 4 ? 0.3 * Math.min(2, up) * me.hp : -0.1;
    if (a.wear) v += 2.5 * a.wear * foe.hp;
    if (a.decoy && !me.decoy && me.hp > 0.35) v += 0.35;
    if (a.forcesOut) v += 0.2 * ((foe.stats.attack || 0) + (foe.stats.specialAttack || 0) + (foe.stats.defense || 0));
    if (a.hazard && s.unseen + s.foes.filter((x) => !x.fainted).length > 1 && s.foeHazards < 1) v += 0.3;
    // Between equal choices, the surer and stronger one, with more uses left.
    return v + 0.02 * a.accuracy + 0.01 * Math.min(3, a.damage) + 0.0001 * a.uses;
  });
  return value.indexOf(Math.max(...value));
}
module.exports = { act };

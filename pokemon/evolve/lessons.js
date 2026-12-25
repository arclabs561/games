"use strict";
// Find a rule player's costly choices. Each option is played out in guessed battles that fit
// what the player had seen, so a lesson never rests on something hidden. The best option and
// the player's own are then compared in fresh guesses, because the first pick may be lucky.
// What both players could read: private lines hold exact HP and come just before the public ones.
const open = log => log.filter((x, i) => !log[i - 1]?.startsWith("|split|") && /^\|(move|switch|drag|cant|turn|faint|win|-[a-z]+)\|/.test(x));
function known(log) {
  const out = {};
  for (const x of log) {
    const f = x.split("|");
    if (f[1] === "move" && f[2].startsWith("p2a: ") && !x.includes("[from]")) (out[f[2].slice(5)] ??= new Set()).add(f[3]);
  }
  return Object.fromEntries(Object.entries(out).map(([k, v]) => [k, [...v]]));
}
module.exports = ({play, stream}, q) => {
  const draw = stream(q.pick >>> 0), found = [];
  // A gain of at least 9 is impossible, so the look-ahead player always keeps the rule player's choice.
  const battle = {...q, player: "search", choices: "entrant", rivalPlayer: q.against, tune: {samples: 2, margin: 9}};
  const first = play({...battle, player: "plan"});
  if (first.winner === "p1" || first.capped) return {lost: false, judged: 0, found};
  let judged = 0;
  globalThis.referee = d => {
    if (d.side.name !== "p1" || judged >= q.most || draw() > q.share) return;
    const hook = globalThis.referee;
    globalThis.referee = null;
    try {
      judged++;
      const worlds = n => Array.from({length: n}, () => ({luck: [0, 0, 0, 0].map(() => Math.floor(draw() * 65536)), guess: Math.floor(draw() * 2 ** 32), tough: true}));
      const mean = x => x.reduce((a, v) => a + v, 0) / x.length, some = worlds(q.screen);
      const rough = d.options.map(o => mean(some.map(w => d.trial(o, w))));
      const best = d.options[rough.indexOf(Math.max(...rough))];
      if (best === d.usual) return;
      const fresh = worlds(q.check), gain = fresh.map(w => d.trial(best, w) - d.trial(d.usual, w)), m = mean(gain);
      const error = Math.sqrt(gain.reduce((a, v) => a + (v - m) ** 2, 0) / (gain.length - 1) / gain.length);
      if (m < q.least || m < 2.5 * error) return;
      const s = d.side, b = s.battle, name = o => {
        const [k, i] = o.split(" ");
        return k === "move" ? s.activeRequest.active?.[0].moves[i - 1]?.id || o : "switch to " + s.pokemon[i - 1].species.name;
      };
      const show = (p, own) => ({species: p.species.name, hp: +(p.hp / p.maxhp).toFixed(2), status: p.status || undefined,
        boosts: Object.fromEntries(Object.entries(p.boosts).filter(e => e[1])), volatiles: Object.keys(p.volatiles).filter(k => own || k === "substitute" || k === "confusion"),
        ...(own ? {moves: p.moveSlots.map(x => `${x.id} ${x.pp}pp`), item: p.item, speed: p.storedStats.spe} : {})});
      const log = open(b.log);
      found.push({game: q.game, against: q.against, turn: b.turn, chose: name(d.usual), better: name(best), gain: +m.toFixed(2), error: +error.toFixed(2),
        options: Object.fromEntries(d.options.map((o, i) => [name(o), +rough[i].toFixed(2)])), me: show(s.active[0], true), foe: show(s.foe.active[0], false),
        bench: s.pokemon.filter(p => !p.isActive).map(p => show(p, true)), foesLeft: s.foe.pokemonLeft, weather: b.field.weather || undefined, foeMovesSeen: known(log), before: log.slice(-120), at: log.length});
    } finally { globalThis.referee = hook; }
  };
  try {
    const log = open(play({...battle, trace: true}).log);
    for (const x of found) { x.after = log.slice(x.at, x.at + 40); delete x.at; }
  } finally { globalThis.referee = null; }
  return {lost: true, judged, found};
};

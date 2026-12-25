"use strict";
// Judge one choice of a rule player, drawn at random, by playing out every option in guessed
// battles that fit what the player had seen. Counting the choices that were fine as well as the
// bad ones gives an honest total. Needs `lesson_code`, which puts the program in the plan's place.
class Done extends Error {}
const open = log => log.filter((x, i) => !log[i - 1]?.startsWith("|split|") && /^\|(move|switch|drag|cant|turn|faint|win|-[a-z]+)\|/.test(x));
function kind(b, side, o) {
  const [what, i] = o.split(" ");
  if (what === "switch") return [side.activeRequest.forceSwitch ? "replacement" : "switch", side.pokemon[i - 1].species.name];
  const m = b.dex.moves.get(side.activeRequest.active[0].moves[i - 1]?.id);
  const up = m.boosts && m.target === "self" && Object.values(m.boosts).some(x => x > 0);
  return [m.selfdestruct ? "explode" : m.category !== "Status" ? "attack" : m.heal || m.id === "rest" || m.id === "wish" ? "heal" : up || m.id === "bellydrum" ? "boost" :
    m.status || m.volatileStatus === "confusion" ? "status" : m.stallingMove ? "protect" : m.forceSwitch || m.id === "haze" ? "phaze" : "other", m.name];
}
module.exports = ({play, stream}, q) => {
  const draw = stream(q.pick >>> 0), at = Math.floor(draw() * q.within);
  let n = 0, out = null;
  globalThis.referee = d => {
    if (d.side.name !== "p1" || n++ !== at) return;
    const hook = globalThis.referee;
    globalThis.referee = null;
    try {
      const worlds = Array.from({length: q.guesses}, () => ({luck: [0, 0, 0, 0].map(() => Math.floor(draw() * 65536)), guess: Math.floor(draw() * 2 ** 32), tough: true}));
      const s = d.side, b = s.battle;
      const show = p => ({species: p.species.name, hp: +(p.hp / p.maxhp).toFixed(2), status: p.status || "", boosts: Object.fromEntries(Object.entries(p.boosts).filter(e => e[1])),
        moves: p.moveSlots.map(x => x.id), item: p.item, on: Object.keys(p.volatiles)});
      out = {at, turn: b.turn, options: d.options.map(o => kind(b, s, o)), usual: d.options.indexOf(d.usual),
        values: d.options.map(o => worlds.map(w => +d.trial(o, w).toFixed(3))),
        me: show(s.active[0]), foe: show(s.foe.active[0]), bench: s.pokemon.filter(p => !p.isActive).map(show), foes: s.foe.pokemon.filter(p => !p.isActive).map(show),
        left: s.pokemonLeft, foesLeft: s.foe.pokemonLeft, before: open(b.log).slice(-30)};
    } finally { globalThis.referee = hook; }
    throw new Done();
  };
  try { play({...q, player: "search", choices: "entrant", rivalPlayer: "plan", tune: {samples: 2, margin: 9}}); }
  catch (e) { if (!(e instanceof Done)) throw e; } finally { globalThis.referee = null; }
  return out || {none: n};
};

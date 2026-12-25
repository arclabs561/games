"use strict";
// Record one random choice of the look-ahead player: the position and how each option did in
// many guessed battles. A network can then learn which option is better, not who is ahead.
const {watch} = require("./plan_player");
class Done extends Error {}
module.exports = ({play, stream}, q) => {
  const draw = stream(q.pick >>> 0), at = Math.floor(draw() * q.within);
  let n = 0, out = null;
  globalThis.referee = d => {
    if (d.side.name !== "p1" || n++ !== at) return;
    const hook = globalThis.referee;
    globalThis.referee = null;
    try {
      const worlds = Array.from({length: q.guesses}, () => ({luck: [0, 0, 0, 0].map(() => Math.floor(draw() * 65536)), guess: Math.floor(draw() * 2 ** 32), tough: draw() < 0.5}));
      const values = d.options.map(o => worlds.map(w => +d.trial(o, w).toFixed(3)));
      const m = watch(d.side), b = d.side.battle, state = b.toJSON();
      state.log = []; state.inputLog = [];
      out = {turn: b.turn, options: d.options, usual: d.options.indexOf(d.usual), chosen: d.options.indexOf(d.best), values, request: d.side.activeRequest,
        // Only these facts about the opponent may become inputs; `state` also holds hidden ones.
        seen: {moves: [...m.seen].map(([k, v]) => [k, [...v]]), items: [...m.items], abilities: [...m.abilities], appeared: d.side.foe.pokemon.map(p => p.isActive || p.previouslySwitchedIn > 0), last: m.last}, state};
    } finally { globalThis.referee = hook; }
    throw new Done();
  };
  try { play(q); } catch (e) { if (!(e instanceof Done)) throw e; } finally { globalThis.referee = null; }
  return out || {none: n};
};

"use strict";
// Prints how often look-ahead changed its mind when only hidden facts changed. Arguments: simulator, program, input, and `cover` if all players answer.
const [, , sim, file, input, cover] = process.argv, fs = require("node:fs"), code = "../pokemon/";
const {Battle, Dex} = require(sim);
require(code + "fast_events").install(require(sim));
const {load, player} = require(code + "evolve/view"), {ahead} = require(code + "evolve/ahead");
const {guessTeam} = require(code + "search_player");
const fresh = load(file), out = {first: 0, firstMoved: 0, asked: 0, moved: 0, live: 0, never: 0, trust: []};
const library = [() => require(code + "plan_player").choose, () => player(fresh)];
const said = p => p.last && JSON.stringify([p.last.usual, p.last.best, [...p.last.gain]]);
const random = x => () => (x = (Math.imul(1664525, x) + 1013904223) >>> 0) / 4294967296;
function begin(g, rival, rules) {
  const gen = Dex.mod(rules).gen, format = {...Dex.formats.get(`gen${gen}customgame`), mod: rules, debug: false};
  const side = (name, team) => ({name, team: structuredClone(team)});
  return new Battle({formatid: `gen${gen}customgame`, format, seed: g.seed, p1: side("p1", g.team), p2: side("p2", rival)});
}
// The same battle, with other facts behind everything the opponent has not shown.
function other(b, sets, seed) {
  const c = Battle.fromJSON(structuredClone({...b.toJSON(), log: b.log.slice(), inputLog: [], lastMoveLine: -1}));
  const r = c.sides[1], appeared = new Set(), eyes = player(fresh), share = r.pokemon.map(p => Math.ceil(48 * p.hp / p.maxhp));
  r.pokemon.forEach((p, i) => { p.position0 = i; if (p.isActive || p.previouslySwitchedIn) appeared.add(i); });
  eyes(c.sides[0]);
  guessTeam(c, {...eyes.memory(c.sides[0]), appeared}, sets, random(seed), r);
  r.pokemon.forEach((p, i) => { p.hp = share[i] && Math.max(1, Math.floor(share[i] * p.maxhp / 48)); });
  r.team = r.pokemon.map(p => p.set);
  c.resetRNG(`1,2,3,${seed}`);
  c.makeRequest(c.requestState);
  return c;
}
for (const {g, rules, sets} of JSON.parse(fs.readFileSync(input))) {
  const make = more => ahead(Battle, fresh, {sets, seed: 5, guesses: 4, turns: cover ? 1 : 20, cover: cover ? +cover : null, library, ...more});
  // Turn one: the opponent leads the same Pokémon with another set and another bench.
  const spare = sets.filter(s => !g.rival.some(r => r.species === s.species));
  const masked = [{...g.rival[0], moves: ["splash"], item: ""}, spare[3], spare[7]];
  const [x, y] = [g.rival, masked].map(rival => { const p = make(); p(begin(g, rival, rules).sides[0]); return said(p); });
  out.first++;
  if (!x || x !== y) out.firstMoved++;
  const b = begin(g, g.rival, rules), players = [player(fresh), player(fresh)], still = make({margin: 99});
  for (let n = 0; !b.ended && n < 12; n++) {
    const picks = b.sides.map((s, i) => s.activeRequest && !s.activeRequest.wait ? players[i](s) : null);
    if (picks[0]) {
      const before = JSON.stringify(b.toJSON());
      if (still(b.sides[0]) !== picks[0]) out.never++;
      if (JSON.stringify(b.toJSON()) !== before) out.live++;
      const [v, w] = n % 3 === 1 ? [11, 77].map(k => { const p = make(); p(other(b, sets, k).sides[0]); return said(p); }) : [];
      if (v && w) { out.asked++; if (v !== w) out.moved++; }
    }
    b.sides.forEach((s, i) => { if (picks[i] && !s.choose(picks[i])) s.choose("default"); });
    b.commitChoices();
  }
  // The opponent was the second player of the library.
  out.trust.push(still.last.weight[1]);
}
console.log(JSON.stringify(out));

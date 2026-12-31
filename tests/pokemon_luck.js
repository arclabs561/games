"use strict";
// Prints what programs are given to choose by lot. Arguments: simulator, folder for programs, battles.
const [, , sim, dir, input] = process.argv, fs = require("node:fs"), path = require("node:path"), code = "../pokemon/";
const {Battle} = require(sim), {battles, drive} = require(code + "match"), begin = battles(require(sim));
require(code + "fast_events").install(require(sim));
const {load, player} = require(code + "evolve/view"), {ahead} = require(code + "evolve/ahead");
const file = (name, text) => { const f = path.join(dir, name); fs.writeFileSync(f, text); return load(f); };
// It takes any of its actions, each as often.
const lot = file("lot.js", "module.exports = {act: s => Math.floor(s.luck * s.actions.length)};");
const spy = file("spy.js", "module.exports = {choose: side => String(side.foe.luck)};");
function play(g, seed) {
  const b = begin({rules: g.rules, team: g.team, rival: g.rival, seed}, false), who = b.sides.map(() => player(lot)), drew = [[], []], did = [];
  drive(b, 60, i => { drew[i].push(player(() => ({choose: s => String(s.luck)}))(b.sides[i])); const c = who[i](b.sides[i]); did.push(c); return c; });
  return {drew: drew.map(x => x.map(Number)), did, end: [b.winner, b.turn]};
}
const games = JSON.parse(fs.readFileSync(input)), out = {plays: games.map(g => [g.seed, g.seed, g.seed.map(x => x + 1)].map(s => play(g, s))), told: null, copies: []};
const g = games[0], b = begin({rules: g.rules, team: g.team, rival: g.rival, seed: g.seed}, false);
try { player(spy)(b.sides[0]); } catch (e) { out.told = e.message; }
// The seeds from which the opponent draws in the copies of a look ahead.
const eye = () => { const p = player(lot); return side => { out.copies.push(String(side.battle.prngSeed)); return p(side); }; };
ahead(Battle, lot, {sets: games.flatMap(x => x.rival), seed: 3, guesses: 4, turns: 1, library: [eye]})(b.sides[0]);
out.real = String(b.prngSeed);
console.log(JSON.stringify(out));

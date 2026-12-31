// Give a type to every Hidden Power that has none.
//
//   node pokemon/ou/hidden.js SHOWDOWN_DIR TEAMS.json USAGE.json OUT.json
//
// Teams guessed from replays say "Hidden Power" without its type or the inborn values (IVs) that decide
// it. Showdown then takes 31 for every IV, which makes the move Dark, a type hardly anyone picks.
// USAGE.json is a month of Smogon's usage statistics, https://www.smogon.com/stats/MONTH/chaos/gen3ou-1500.json,
// or a file with `pokemon`: for each species its `usage` and `moves`, the share of its sets with each move.
// A set that trained only one attacking stat gets a type of that kind.
// A set's type depends on its team and place alone, so running this again gives the same teams.
'use strict';
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const [showdown, from, usage, to] = process.argv.slice(2);
const { Dex, Teams, TeamValidator } = require(path.join(path.resolve(showdown), 'dist/sim'));
const dex = Dex.forFormat('gen3ou'), rules = TeamValidator.get('gen3ou');
const id = s => s.toLowerCase().replace(/[^a-z0-9]/g, '');
// Before Generation 4 the type of a move decided which attacking stat it used.
const PHYSICAL = new Set(['fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel']);

const odds = {}, all = {}, given = JSON.parse(fs.readFileSync(usage));
// Smogon gives weights. Every set has one ability, so those add up to the weight of all sets.
const parts = ({ usage, Moves, Abilities }) => {
  const sets = Object.values(Abilities).reduce((a, b) => a + b, 0);
  return { usage, moves: Object.fromEntries(Object.entries(Moves).map(([move, w]) => [move, w / sets])) };
};
const known = given.pokemon || Object.fromEntries(Object.entries(given.data).map(([k, v]) => [k, parts(v)]));
for (const [species, { moves, usage: share }] of Object.entries(known)) {
  for (const [move, part] of Object.entries(moves)) {
    const type = /^hiddenpower([a-z]+)$/.exec(move)?.[1];
    if (!type) continue;
    (odds[id(species)] ??= {})[type] = part;
    all[type] = (all[type] || 0) + part * share;
  }
}
function pick(table, luck) {
  const rows = Object.entries(table).sort(([a], [b]) => (a < b ? -1 : 1));
  let left = luck * rows.reduce((a, [, w]) => a + w, 0);
  for (const [type, w] of rows) if ((left -= w) <= 0) return type;
  return rows.at(-1)[0];
}
const count = { teams: 0, given: 0, byOthers: 0, refused: 0 }, types = {};
function mend(packed) {
  const team = Teams.unpack(packed);
  let touched = false;
  team.forEach((set, place) => {
    const at = set.moves.findIndex(m => id(m) === 'hiddenpower');
    // The validator that packed the teams wrote Dark into such sets as if someone had chosen it.
    if (at < 0 || (set.hpType && set.hpType !== 'Dark') || Object.values(set.ivs || {}).some(v => v !== 31)) return;
    const { atk = 0, spa = 0 } = set.evs || {};
    const fits = type => (atk && !spa ? PHYSICAL.has(type) : spa && !atk ? !PHYSICAL.has(type) : true);
    const only = table => Object.fromEntries(Object.entries(table).filter(([type]) => fits(type)));
    const own = odds[id(set.species || set.name)] || {};
    let table = only(own);
    if (!Object.keys(table).length) table = own;
    if (!Object.keys(table).length) { table = only(all); count.byOthers++; }
    const hash = crypto.createHash('sha256').update(`${packed} ${place}`).digest();
    const type = pick(table, hash.readUInt32BE() / 2 ** 32), name = type[0].toUpperCase() + type.slice(1);
    set.moves[at] = `Hidden Power ${name}`;
    set.ivs = { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31, ...dex.types.get(name).HPivs };
    delete set.hpType;
    types[type] = (types[type] || 0) + 1;
    count.given++;
    touched = true;
  });
  if (!touched) return packed;
  count.teams++;
  const problems = rules.validateTeam(team);
  if (!problems) return Teams.pack(team);
  count.refused++;
  if (count.refused <= 3) console.error(problems.join('; '));
  return null;
}
const teams = JSON.parse(fs.readFileSync(from));
const out = Object.fromEntries(Object.entries(teams).map(([k, list]) => [k, list.map(mend).filter(Boolean)]));
fs.writeFileSync(to, JSON.stringify(out));
console.log(JSON.stringify({ ...count, types, kept: Object.fromEntries(Object.entries(out).map(([k, v]) => [k, v.length])) }));

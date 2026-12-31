// Add unusual but legal teams to a file of training teams.
//
//   node pokemon/ou/strange.js SHOWDOWN_DIR TEAMS.json COUNT OUT.json [KEEP_AWAY.json ...]
//
// Human teams resemble each other, and a player that has only met those misjudges other ones. Each new
// team is a training team with one to six members changed: half the changes give a member some other
// moves, item, ability, nature and EVs that it may have, and half put another species in its place. No
// new team has the six species of a team in the "test" list of TEAMS.json or of a KEEP_AWAY file.
'use strict';
const fs = require('fs');
const path = require('path');

const [showdown, from, count, to, ...away] = process.argv.slice(2);
const { Dex, Teams, TeamValidator } = require(path.join(path.resolve(showdown), 'dist/sim'));
const dex = Dex.forFormat('gen3ou'), rules = TeamValidator.get('gen3ou');
const read = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const pool = read(from);
const six = team => team.map(s => dex.species.get(s.species).id).sort().join();
const taken = new Set([pool, ...away.map(read)].flatMap(p => p.test).map(t => six(Teams.unpack(t))));

let state = 20261230;
const rng = n => {  // mulberry32, so that a rerun makes the same teams
  state = (state + 0x6d2b79f5) | 0;
  let t = Math.imul(state ^ (state >>> 15), 1 | state);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) % n;
};
const one = list => list[rng(list.length)];

// What the training teams use, each as often as it is used there. Moves and items nobody uses would
// mostly make teams that lose whatever is done with them.
const sets = pool.train.flatMap(t => Teams.unpack(t));
const usedBy = {}, items = sets.map(s => s.item), spreads = sets.map(s => [s.nature, s.evs]);
for (const s of sets) (usedBy[dex.species.get(s.species).id] ||= []).push(...s.moves.map(m => dex.moves.get(m).id));
const popular = new Set(Object.values(usedBy).flat());
const species = dex.species.all().filter(s => s.exists && !s.isNonstandard && s.gen <= 3 && !s.nfe && !s.forme && s.tier !== 'Uber');
const learns = {};
const moves = s => learns[s.id] ||= [...dex.species.getMovePool(s.id)].filter(m => popular.has(m) && !m.startsWith('hiddenpower')).sort();

function change(old) {
  const s = rng(2) ? dex.species.get(old.species) : one(species);
  const can = moves(s), known = (usedBy[s.id] || []).filter(m => can.includes(m)), chosen = new Set();
  // Half of the moves from what others of the species use.
  for (let k = 0; k < 40 && chosen.size < Math.min(4, can.length); k++) chosen.add(one(known.length && rng(2) ? known : can));
  const [nature, evs] = one(spreads);
  return { ...old, name: '', species: s.name, gender: '', ability: one(Object.values(s.abilities)), item: one(items), moves: [...chosen], nature, evs, ivs: undefined };
}

const seen = new Set(pool.train), made = [], changed = [0, 0, 0, 0, 0, 0, 0];
let tries = 0;
while (made.length < +count) {
  if (++tries > 60 * count) throw Error(`only ${made.length} teams after ${tries} tries`);
  const team = Teams.unpack(one(pool.train)), n = 1 + rng(6);
  for (const k of [0, 1, 2, 3, 4, 5].sort(() => rng(3) - 1).slice(0, n)) {
    // The validator changes the set it checks. A few tries, then the member stays as it was.
    for (let t = 0; t < 12; t++) {
      const next = change(team[k]);
      if (!rules.validateTeam([structuredClone(next)])) { team[k] = next; break; }
    }
  }
  if (rules.validateTeam(team) || taken.has(six(team))) continue;
  const packed = Teams.pack(team);
  if (seen.has(packed)) continue;
  seen.add(packed); made.push(packed); changed[n]++;
}
fs.writeFileSync(to, JSON.stringify({ ...pool, train: [...pool.train, ...made] }));
console.log(JSON.stringify({ human: pool.train.length, made: made.length, tries, changed: changed.slice(1), species: new Set(made.flatMap(t => Teams.unpack(t).map(s => s.species))).size }));

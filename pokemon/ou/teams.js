// Pack team files for the engine and keep the ones that are legal in Gen 3 OU.
//
//   node pokemon/ou/teams.js SHOWDOWN_DIR TEAMS_DIR OUT.json
//
// SHOWDOWN_DIR is a built checkout of Pokemon Showdown. TEAMS_DIR is searched for .txt files in
// Showdown's export format. One team in eight is set aside for testing. The choice depends only on
// the team's six species, so near-copies of a team land on the same side.
'use strict';
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const [showdown, from, to] = process.argv.slice(2).map(p => path.resolve(p));
const { Teams, TeamValidator } = require(path.join(showdown, 'dist/sim'));
const rules = TeamValidator.get('gen3ou');

const files = fs.readdirSync(from, { recursive: true })
  .map(String).filter(f => f.endsWith('.txt')).sort();
const seen = new Set();
const out = { train: [], test: [] };
const dropped = {};
for (const file of files) {
  const team = Teams.import(fs.readFileSync(path.join(from, file), 'utf8'));
  // The validator also fills in what an export leaves out, so it runs before packing.
  const problems = team ? rules.validateTeam(team) : ['unreadable'];
  if (problems || team.length !== 6) {
    const why = problems ? problems[0] : 'not six';
    dropped[why] = (dropped[why] || 0) + 1;
    continue;
  }
  const packed = Teams.pack(team);
  if (seen.has(packed)) continue;
  seen.add(packed);
  const species = team.map(s => s.species).sort().join();
  const pick = crypto.createHash('sha256').update(species).digest()[0] % 8;
  out[pick === 0 ? 'test' : 'train'].push(packed);
}
fs.writeFileSync(to, JSON.stringify(out));
console.log(JSON.stringify({ files: files.length, train: out.train.length, test: out.test.length, dropped }, null, 1));

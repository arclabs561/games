"use strict";
// Which moves, Pokémon, items and abilities does a player's code call by name?
// names.js SHOWDOWN FILE... prints one JSON line per file.
const fs = require("node:fs");
// Types and weather are properties of the game, though some share a name with a move.
const GENERAL = new Set("psychic raindance sunnyday sandstorm hail".split(" "));
function lists(Dex) {
  const out = new Map(), dex = Dex.mod("gen4");
  for (const kind of ["moves", "species", "items", "abilities"]) for (const x of dex[kind].all()) if (x.id && x.gen <= 4 && !GENERAL.has(x.id) && !out.has(x.id)) out.set(x.id, kind);
  return out;
}
function named(text, known) {
  const code = text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[^:"'`])\/\/.*$/gm, "$1"), found = {};
  const see = x => { const k = known.get(x.toLowerCase().replace(/[^a-z0-9]/g, "")); if (k) (found[k] ??= {})[x] = (found[k][x] || 0) + 1; };
  // Whole strings, and each word of a string that lists several.
  for (const m of code.matchAll(/"([^"\n]*)"|'([^'\n]*)'|`([^`]*)`/g)) { const s = m[1] ?? m[2] ?? m[3]; for (const w of new Set([s, ...s.split(/[\s,|]+/)])) see(w); }
  // Properties such as foe.volatiles.leechseed, and object keys.
  for (const m of code.matchAll(/(?:volatiles|sideConditions)\??\.(\w+)|[{,]\s*([a-z]{4,})\s*:/g)) see(m[1] ?? m[2]);
  return found;
}
module.exports = {lists, named};
if (require.main === module) {
  const known = lists(require(process.argv[2]).Dex);
  for (const f of process.argv.slice(3)) console.log(JSON.stringify({file: f, ...named(fs.readFileSync(f, "utf8"), known)}));
}

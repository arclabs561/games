"use strict";
// Every Pokémon of a game with what it can have: universe.js SIM RULES. The simulator's validator has the last word on a whole set.
const {Dex} = require(process.argv[2]), book = Dex.formats.get(process.argv[3]), dex = Dex.mod(book.exists ? book.mod : process.argv[3]), gen = dex.gen;
// What a format of Showdown bans is left out here, or most random sets would be drawn in vain. Baton Pass has bans that take a whole team to see, so evolved teams do without it there.
const table = book.exists && Dex.formats.getRuleTable(book);
const barred = x => table && (x.effectType === "Pokemon" ? table.isBannedSpecies(x) : x.id === "batonpass" || table.isBanned(x.effectType.toLowerCase() + ":" + x.id));
const real = x => x.gen <= gen && !x.isNonstandard && !barred(x);
const species = dex.species.all().filter(s => s.num > 0 && real(s) && !s.battleOnly).map(s => {
  const moves = new Set();
  // What it learns itself, and what it could learn before it evolved.
  for (let c = s; c?.exists; c = c.prevo ? dex.species.get(c.prevo) : c.changesFrom ? dex.species.get(c.changesFrom) : null) {
    const own = dex.species.getLearnsetData(c.id).learnset || dex.species.getLearnsetData(dex.species.get(c.baseSpecies).id).learnset || {};
    for (const [m, how] of Object.entries(own)) if (how.some(x => Number(x[0]) <= gen) && real(dex.moves.get(m))) moves.add(m);
  }
  const abilities = gen < 3 ? ["No Ability"] : ["0", "1"].map(k => s.abilities[k]).filter(a => a && dex.abilities.get(a).gen <= gen && !barred(dex.abilities.get(a)));
  return {name: s.name, number: s.num, moves: [...moves], abilities, genders: s.gender ? [s.gender] : ["M", "F"], item: s.requiredItem || null, types: s.types, stats: s.baseStats};
}).filter(s => s.moves.length && s.abilities.length);
const items = gen < 2 ? [""] : dex.items.all().filter(i => real(i) && !i.isPokeball && !i.itemUser && !i.onPlate).map(i => i.name);
// What an attack does on average each turn, before type and stats: its power times its accuracy, half if it takes two turns, and nothing if the user faints from it.
const HARD = new Set(["Normal", "Fighting", "Flying", "Ground", "Rock", "Bug", "Ghost", "Poison", "Steel"]);
const attacks = Object.fromEntries(dex.moves.all().filter(m => real(m) && m.basePower > 0 && !m.selfdestruct).map(m => [m.id,
  {power: m.basePower * (m.accuracy === true ? 1 : m.accuracy / 100) / (m.flags.charge || m.flags.recharge ? 2 : 1), type: m.type, stat: (gen < 4 ? HARD.has(m.type) : m.category === "Physical") ? "atk" : "spa"}]));
const natures = gen < 3 ? {Serious: {}} : Object.fromEntries(dex.natures.all().map(n => [n.name, {plus: n.plus, minus: n.minus}]));
// The best inborn values that give Hidden Power each type. Before the third generation they are not used.
const hidden = Object.fromEntries(gen < 3 ? [] : dex.types.all().filter(t => t.HPivs && real(t) && !["Normal", "Fairy", "Stellar"].includes(t.name))
  .map(t => [t.name, {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31, ...t.HPivs}]));
console.log(JSON.stringify({gen, hidden, species, items, attacks, natures: Object.keys(natures), bends: natures}));

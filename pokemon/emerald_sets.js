// Emerald level-up moves through the specimen's level, plus reusable HMs.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const id = (s) => s.toLowerCase().replace(/[^a-z0-9]/g, "");
const HM = new Set([
  "CUT",
  "FLY",
  "SURF",
  "STRENGTH",
  "FLASH",
  "ROCK_SMASH",
  "WATERFALL",
  "DIVE",
]);
function suitable(m) {
  return (
    m.exists &&
    m.gen <= 3 &&
    m.category !== "Status" &&
    m.basePower > 0 &&
    !m.basePowerCallback &&
    !m.damageCallback &&
    !m.damage &&
    !m.multihit &&
    !m.selfdestruct &&
    !m.selfSwitch &&
    !m.forceSwitch &&
    !m.volatileStatus &&
    !m.flags.charge &&
    !m.flags.recharge &&
    !m.stallingMove &&
    m.priority >= 0 &&
    ![
      "bide",
      "counter",
      "mirrorcoat",
      "pursuit",
      "rage",
      "rollout",
      "iceball",
      "furycutter",
      "futuresight",
      "doomdesire",
      "focuspunch",
      "snore",
      "dreameater",
      "spitup",
      "triplekick",
      "outrage",
      "thrash",
      "petaldance",
    ].includes(m.id)
  );
}
function build(sim, root, specimens) {
  const { Dex, TeamValidator } = require(sim);
  const dex = Dex.mod("gen3");
  const dir = path.join(root, "src/data/pokemon");
  const pointers = fs.readFileSync(
    path.join(dir, "level_up_learnset_pointers.h"),
    "utf8",
  );
  const levels = fs.readFileSync(
    path.join(dir, "level_up_learnsets.h"),
    "utf8",
  );
  const machines = fs.readFileSync(path.join(dir, "tmhm_learnsets.h"), "utf8");
  const tables = new Map(
    [...levels.matchAll(/static const u16 (\w+)\[\] = \{([\s\S]*?)\};/g)].map(
      (m) => [m[1], m[2]],
    ),
  );
  const speciesPointers = new Map(
    [...pointers.matchAll(/\[SPECIES_(\w+)\] = (\w+)/g)].map((m) => [
      id(m[1]),
      m[2],
    ]),
  );
  const hms = new Map(
    [
      ...machines.matchAll(
        /\[SPECIES_(\w+)\] = \{ \.learnset = \{([\s\S]*?)\} \}/g,
      ),
    ].map((m) => [id(m[1]), m[2]]),
  );
  const validator = new TeamValidator({
    ...Dex.formats.get("gen3customgame"),
    name: "Emerald obtainable",
    ruleset: ["Obtainable", "Max Level = 50"],
  });
  const sets = {},
    excluded = {};
  for (const [name, input] of Object.entries(specimens)) {
    const species = dex.species.get(name);
    const key = species.id;
    const table = tables.get(speciesPointers.get(key));
    if (!species.exists || species.gen > 3 || !table) {
      excluded[name] = "No matching Emerald species learnset";
      continue;
    }
    const sources = new Map();
    for (const m of table.matchAll(/LEVEL_UP_MOVE\(\s*(\d+), MOVE_(\w+)\)/g))
      if (+m[1] <= input.level)
        sources.set(id(m[2]), `level ${m[1]} or Move Reminder`);
    for (const m of (hms.get(key) || "").matchAll(/\.(\w+) = TRUE/g))
      if (HM.has(m[1])) sources.set(id(m[1]), "reusable HM");
    const options = [...sources.keys()]
      .map((m) => dex.moves.get(m))
      .filter(suitable);
    const score = (m) =>
      m.basePower *
      (m.accuracy === true ? 1 : m.accuracy / 100) *
      (species.types.includes(m.type) ? 1.5 : 1) *
      species.baseStats[m.category === "Physical" ? "atk" : "spa"];
    options.sort((a, b) => score(b) - score(a) || a.id.localeCompare(b.id));
    const selected = [],
      types = new Set();
    for (const m of options)
      if (!types.has(m.type) && selected.length < 4) {
        selected.push(m);
        types.add(m.type);
      }
    for (const m of options)
      if (selected.length < 4 && !selected.includes(m)) selected.push(m);
    if (!selected.length) {
      excluded[name] = "No supported positive-power level-up or HM attack";
      continue;
    }
    const set = {
      ...structuredClone(input),
      species: species.name,
      ability: species.abilities["0"],
      moves: selected.map((m) => m.name),
    };
    const problems = validator.validateTeam([structuredClone(set)]);
    if (problems) {
      excluded[name] = problems.join("; ");
      continue;
    }
    sets[name] = set;
  }
  return { sets, excluded };
}
module.exports = { build, suitable };

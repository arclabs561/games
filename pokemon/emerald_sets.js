// Emerald level-up moves through the specimen's level, plus reusable HMs.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const id = (s) => s.toLowerCase().replace(/[^a-z0-9]/g, "");
const specials = {
  Silcoon: ["Tackle", "Poison Sting"],
  Cascoon: ["Tackle", "Poison Sting"],
  Abra: ["Psychic"],
  Ditto: ["Transform"],
  Wynaut: ["Counter", "Mirror Coat", "Safeguard", "Destiny Bond"],
  Wobbuffet: ["Counter", "Mirror Coat", "Safeguard", "Destiny Bond"],
  Smeargle: ["Spore", "Strength", "Surf", "Wing Attack"],
};
const weather = {
  Gyarados: "Rain Dance",
  Torkoal: "Sunny Day",
  Flygon: "Sandstorm",
  Walrein: "Hail",
};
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
      "fakeout",
      "uproar",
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
  const provenance = {},
    sets = {},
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
    if (specials[name]) {
      selected.splice(
        0,
        selected.length,
        ...specials[name].map((m) => dex.moves.get(m)),
      );
      for (const m of selected)
        if (!sources.has(m.id))
          sources.set(
            m.id,
            name === "Smeargle"
              ? "Sketch an ally in a repeatable double battle"
              : name === "Abra"
                ? "TM29 Mauville Game Corner (3500 coins)"
                : "Retain from Wurmple at evolution",
          );
    }
    if (weather[name]) {
      const m = dex.moves.get(weather[name]);
      selected.splice(3, 1, m);
      if (!sources.has(m.id))
        sources.set(m.id, name === "Flygon" ? "TM37" : "TM11");
    }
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
    provenance[name] = Object.fromEntries(
      selected.map((m) => {
        const source =
          sources.get(m.id) ??
          sources.get(
            [...sources.keys()].find((k) => dex.moves.get(k).id === m.id),
          );
        if (!source) throw Error("Missing source " + m.name);
        return [m.name, source];
      }),
    );
  }
  return { sets, excluded, provenance };
}
module.exports = { build, suitable };

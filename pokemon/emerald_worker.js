"use strict";
// Use the ordinary move PP of a freshly generated Frontier opponent. Showdown
// otherwise assumes three PP Ups, even for sets with no declared PP budget.
const { Battle, Dex, TeamValidator } = require(process.argv[2]);
// A third argument names a pokeemerald checkout and selects its trainer AI script.
// Without it the opponent is the approximation recorded in P14.
const approximate = require("./emerald_ai");
const script = require("./emerald_script");
const tables = process.argv[3] && script.load(process.argv[3]);
const player = require("./emerald_player");
const dex = Dex.mod("gen3");
class Frontier extends Battle {
  calculatePP(move) {
    return move.pp;
  }
  start() {
    for (const side of this.sides) {
      for (const mon of side.pokemon) mon.ppUps.fill(0);
    }
    super.start();
  }
}
function validate(teams) {
  const validator = new TeamValidator({
    ...Dex.formats.get("gen3customgame"),
    name: "Tower entry",
    ruleset: ["Obtainable", "Max Level = 50"],
  });
  for (const team of teams) {
    const errors = validator.validateTeam(structuredClone(team));
    if (errors) throw Error(errors.join(" / "));
  }
  return teams.length;
}
function play({ team, trainer, rival, seed, aiSeed, trace }) {
  for (const mon of rival) {
    if (
      !dex.species.get(mon.species).exists ||
      !dex.abilities.get(mon.ability).exists ||
      (mon.item && !dex.items.get(mon.item).exists) ||
      !dex.natures.get(mon.nature).exists ||
      mon.moves.some((m) => !dex.moves.get(m).exists)
    )
      throw Error("Unknown opponent set " + JSON.stringify(mon));
  }
  const b = new Frontier({
    formatid: "gen3customgame",
    seed,
    p1: { name: "p1", team: structuredClone(team) },
    p2: { name: "p2", team: structuredClone(rival) },
  });
  const commands = [];
  // Keep trainer choices on their own deterministic random stream.
  const rng = () =>
    (aiSeed = (Math.imul(1664525, aiSeed) + 1013904223) >>> 0) / 4294967296;
  try {
    const pp = b.sides.map((s) =>
      s.pokemon.map((p) => p.moveSlots.map((m) => m.maxpp)),
    );
    for (const s of b.sides)
      for (const p of s.pokemon) {
        if (
          p.moveSlots.length !== p.set.moves.length ||
          p.ppUps.some(Boolean) ||
          p.moveSlots.some((m) => m.maxpp !== dex.moves.get(m.id).pp)
        )
          throw Error("Invalid PP or moves");
      }
    while (!b.ended && b.turn <= 1000) {
      if (commands.length > 4000) throw Error("Excessive requests");
      const choices = [
        player.choose(b.p1),
        tables
          ? script.choose(tables, b.p2, rng)
          : approximate.choose(b.p2, rng, trainer),
      ];
      commands.push(choices);
      for (let i = 0; i < 2; i++) {
        if (choices[i] && !b.sides[i].choose(choices[i]))
          throw Error(
            JSON.stringify({
              seed,
              turn: b.turn,
              side: i,
              choices,
              error: b.sides[i].choice.error,
            }),
          );
      }
      if (!b.allChoicesDone()) throw Error("Missing choice " + seed);
      b.commitChoices();
    }
    const result = {
      winner: b.winner || "",
      turn: b.turn,
      capped: !b.ended || b.turn > 1000,
      commands,
    };
    if (trace)
      Object.assign(result, {
        pp,
        log: b.log.filter((v) => !v.startsWith("|t:")),
      });
    return result;
  } finally {
    b.destroy();
  }
}
const input = require("node:readline").createInterface({
  input: process.stdin,
});
input.on("line", (line) => {
  const request = JSON.parse(line);
  console.log(
    JSON.stringify(
      request.check ? validate(request.check) : request.games.map(play),
    ),
  );
});

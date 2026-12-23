"use strict";
// Use the ordinary move PP of a freshly generated Frontier opponent. Showdown
// otherwise assumes three PP Ups, even for sets with no declared PP budget.
const { Battle, Dex, TeamValidator } = require(process.argv[2]);
const opponent = require("./emerald_ai");
const script = process.argv[3] && require("./emerald_script");
const tables = script && script.load(process.argv[3]);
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
function checkParty(party, level) {
  const species = new Set(), items = new Set();
  const banned = new Set([150,151,249,250,251,382,383,384,385,386]);
  if (party.length !== 3 || !Number.isInteger(level) || level<60 || level>100)
    throw Error("Open Level singles requires three members");
  for(const m of party) {
    const {num}=dex.species.get(m.species);
    const item=dex.items.get(m.item || "").id;
    if (!(num>0 && num<=386) || banned.has(num) || species.has(num) ||
        m.level!==level || !m.moves.length || m.moves.length>4 ||
        (item && items.has(item))) throw Error("Invalid Open Level party "+m.species);
    species.add(num);
    items.add(item);
  }
}
function play(game) {
  const { team, trainer, rival, seed, aiSeed: initialSeed, trace, program, opening,
          ladder, controller, frontier, remember, facility } = game;
  let aiSeed = initialSeed;
  if (frontier && !tables) throw Error("Missing Emerald trainer scripts");
  if (facility) {
    const run = {arena: () => require("./facility_arena"), palace: () => require("./facility_palace"),
      endurance: () => require("./facility_endurance")};
    if (!tables || !Object.hasOwn(run, facility)) throw Error("Unknown or unavailable facility");
    return run[facility]().run(Frontier, {...game, root:process.argv[3]});
  }
  if (ladder || opening) {
    checkParty(team,team[0]?.level);
    checkParty(rival,team[0]?.level);
  }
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
  b.emeraldBar = Boolean(ladder || frontier);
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
      const select = [
        () => controller ? controller.choose(b.p1) :
        opening && !commands.length ? opening :
          program ? require("./program_player").choose(b.p1, program) : player.choose(b.p1, {remember}),
        () => tables ? script.choose(tables, b.p2, rng, {remember:frontier}) :
          (ladder ? require("./p20_ai") : opponent).choose(b.p2, rng, trainer),
      ];
      const choices = select.map(fn => fn());
      if (opening && !commands.length && opening.startsWith("switch "))
        player.noteSwitch(b.p1);
      commands.push(choices);
      for (let i = 0; i < 2; i++) {
        const side = b.sides[i];
        const rejected = new Set();
        while (choices[i] && !side.choose(choices[i])) {
          // Imprison can reveal a disabled move only after submitting it.
          const slot = /^move ([1-4])$/.exec(choices[i]);
          if (slot && !rejected.has(slot[1]) &&
              /^Can't move: .* is disabled$/.test(side.choice.error) &&
              side.activeRequest.active[0].moves[Number(slot[1]) - 1]?.disabled) {
            rejected.add(slot[1]);
            choices[i] = select[i]();
            continue;
          }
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
function streak(request) {
  const played = [];
  for (const game of request.streak) {
    const result = play({...game,team:request.team,frontier:true,remember:request.remember});
    played.push(result);
    if (result.capped || result.winner !== "p1") break;
  }
  return played;
}
function climb(request) {
  const played = [];
  for (const game of request.ladder) {
    let controller;
    if (request.model) {
      const net = require("./p21_policy");
      controller = net.controller(request.model, null, null, false);
    }
    const b = play({...game,team:request.team,program:request.program,ladder:true,controller});
    played.push(b);
    if (b.capped || b.winner !== "p1") break;
  }
  return played;
}
const input = require("node:readline").createInterface({
  input: process.stdin,
});
input.on("line", (line) => {
  const request = JSON.parse(line);
  console.log(
    JSON.stringify(
      request.streak ? streak(request) : request.batch ? require("./p21_policy").run(request,play,player) :
      request.ladder ? climb(request) : request.check ? validate(request.check) : request.games.map(play),
    ),
  );
});

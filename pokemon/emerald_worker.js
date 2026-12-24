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
// Enumerate actual singles commands, including mandatory replacements and waits.
// Use the engine's trap flag only for offline legality, never to score an action.
function decision(side,at) {
  const req=side.activeRequest, me=side.active[0];
  const choices=[], moves=[];
  const forced=Boolean(req?.forceSwitch?.[0]);
  if (req && !req.wait) {
    if (!forced) {
      const active=req.active[0];
      active.moves.forEach((move,i)=>{
        moves.push(move.move);
        if (!move.disabled && move.pp!==0) choices.push("move "+(i+1));
      });
      if (!choices.length) choices.push("move 1");
    }
    if (forced || (!req.active[0].trapped && !me.trapped))
      side.pokemon.forEach((p,i)=>{if(!p.fainted && !p.isActive) choices.push("switch "+(i+1))});
  }
  return {at,turn:side.battle.turn,forced,choices,moves,active:me.species.name,
    bench:side.pokemon.map(p=>p.species.name),foe:side.foe.active[0].species.name};
}
function fanout(game) {
  const nodes=[];
  return {base:play({...game,nodes}),nodes};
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
      const fork = game.branch?.at===commands.length;
      const node = game.nodes || fork ? decision(b.p1,commands.length) : null;
      if (game.nodes) game.nodes.push(node);
      if (fork && !node.choices.includes(game.branch.choice)) throw Error("Illegal branch");
      const select = [
        () => fork ? game.branch.choice : controller ? controller.choose(b.p1) :
        opening && !commands.length ? opening :
          program ? require("./program_player").choose(b.p1, program, {remember,dynamicMoves:game.dynamicMoves || game.buildAware,buildAware:game.buildAware}) : player.choose(b.p1, {remember,dynamicMoves:game.dynamicMoves || game.buildAware,buildAware:game.buildAware}),
        () => tables ? script.choose(tables, b.p2, rng, {remember:frontier}) :
          (ladder ? require("./p20_ai") : opponent).choose(b.p2, rng, trainer),
      ];
      const choices = select.map(fn => fn());
      if ((fork && choices[0].startsWith("switch ")) || (opening && !commands.length && opening.startsWith("switch ")))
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
      if (node && choices[0] && !node.choices.includes(choices[0])) throw Error("Choice missing from branch set");
      b.commitChoices();
    }
    if (game.branch && commands[game.branch.at]?.[0] !== game.branch.choice)
      throw Error("Branch did not execute");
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
    const controller = request.p64 ? require("./p64").controller(request.p64) : undefined;
    const result = play({...game,team:request.team,frontier:true,remember:request.remember,buildAware:request.buildAware,program:request.program,controller});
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
let schedules;
function evaluateTeam(team,buildAware,program){
  let games=0,caps=0;
  const lengths=schedules.map(panel=>{
    const path=streak({team,streak:panel,buildAware,program});
    games+=path.length;
    const last=path[path.length-1];
    caps+=Number(last.capped);
    return path.length-Number(last.capped||last.winner!=="p1");
  });
  return {games,caps,lengths};
}
const input = require("node:readline").createInterface({
  input: process.stdin,
});
input.on("line", (line) => {
  const request = JSON.parse(line);
  if(request.schedules){
    schedules=request.schedules;
    if(!schedules.length||!schedules.every(panel=>panel.length===70))throw Error("Expected Tower schedules");
    console.log(schedules.length);
    return;
  }
  if(request.evaluateTeams){
    if(request.programs !== undefined && (!Array.isArray(request.programs) ||
      request.programs.length !== request.evaluateTeams.length ||
      request.programs.some(p=>p !== null && (!Array.isArray(p) ||
        p.some(rule=>!Array.isArray(rule)||rule.length!==2||rule.some(v=>typeof v!=="string"))))))
      throw Error("Programs must match teams and contain condition/action pairs or null");
    console.log(JSON.stringify(request.evaluateTeams.map((team,i)=>evaluateTeam(
      team,request.buildAware,request.programs?.[i]
    ))));
    return;
  }
  console.log(
    JSON.stringify(
      request.fanout ? fanout(request.fanout) : request.streak ? streak(request) : request.batch ? require("./p21_policy").run(request,play,player) :
      request.ladder ? climb(request) : request.check ? validate(request.check) : request.games.map(play),
    ),
  );
});
